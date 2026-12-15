"""Render a Cognisom run to RTX frames on Modal's serverless GPUs.

Why this exists
---------------
The RTX video that ships on the site was rendered on an EC2 box that no
longer boots: ``cognisom-rtx`` is pinned to us-west-2d by its root volume
and that pool returned ``InsufficientInstanceCapacity`` on every attempt
of 2026-12-14. The machine with the VERIFIED Isaac navigation setup was a
different one -- a g5.2xlarge removed on 2026-12-11 that survives only as
``ami-0633b17696f39f19d``. So there is no running GPU to render on.

Modal has the same silicon per-second with no idle charge, and the
approach is already proven on this account: ``sim/isaac/modal/isaac_modal.py``
in the Cogs project ran Isaac Sim 6.1.0 on Modal 41 times on 1-4 October
2026. This file is that recipe pointed at a Cognisom stage.

PICK THE GPU BY ITS RT CORES, NOT ITS PRICE
-------------------------------------------
Omniverse path-traces. The datacenter compute parts -- A100 (GA100),
H100/H200 (Hopper), B200/B300 (GB100) -- have NO RT cores at all. An H100
at $3.95/h renders this scene slower than an L4 at $0.80/h. Only these
are worth asking for:

    RTX-PRO-6000  $3.03/h  Blackwell, 96 GB, 4th-gen RT   <- iterate here
    L40S          $1.95/h  Ada,       48 GB, 3rd-gen RT   <- fallback
    A10G          $1.10/h  Ampere,    24 GB, 2nd-gen RT
    L4            $0.80/h  Ada,       24 GB, 3rd-gen but 72 W

Usage
-----
    # 0. one-time: put the stage on the volume (it is ~80 MB; keeping it
    #    out of the image means a script edit does not re-upload it)
    modal volume put cognisom-isaac-out <local>.usdc stages/demo_run.usdc

    # 1. does Kit start on this GPU/driver, and what launchers exist?
    modal run cognisom/omniverse/modal/cognisom_isaac_modal.py::probe

    # 2. render
    modal run --detach cognisom/omniverse/modal/cognisom_isaac_modal.py \
        --stage stages/demo_run.usdc --gpu RTX-PRO-6000

    # 3. collect
    modal volume ls  cognisom-isaac-out
    modal volume get cognisom-isaac-out <run>/rtx_demo.mp4 .

The capture script this drives is ``../isaac6/capture_cognisom_frames.py``.
It hashes every frame and prints ``DISTINCT n/m`` because a previous
capture in this project published a GIF that was one frame repeated. Do
not delete that check to make a log quieter.
"""
import pathlib
import subprocess
import time

import modal

_HERE = pathlib.Path(__file__).resolve()
# Locally this file is <repo>/cognisom/omniverse/modal/, so the repo is
# four levels up. INSIDE the container it is /root/, which has two
# parents, and parents[3] raises IndexError at import time -- the module
# is imported in the container too, to find the function, so an
# unguarded index here crash-loops every container before any GPU work
# starts. Only the local client needs the real path: it is what
# add_local_file reads from.
REPO = (_HERE.parents[3] if len(_HERE.parents) > 3
        and (_HERE.parents[3] / "cognisom").exists()
        else pathlib.Path("/opt/cognisom"))
ISAAC6 = REPO / "cognisom" / "omniverse" / "isaac6"

app = modal.App("cognisom-isaac")

# Anonymous NGC pull; no key anywhere. 6.1.0 rather than the 6.0.0 the
# README pins: 6.0.0 logs an AttributeError from its own extension that
# the README says 6.0.1 may fix, and Cogs ran 6.1.0 on Modal 41 times.
ISAAC = "nvcr.io/nvidia/isaac-sim:6.1.0"

image = (
    modal.Image.from_registry(ISAAC, add_python="3.11")
    # The image's ENTRYPOINT is the streaming GUI; we run commands.
    .entrypoint([])
    .env({
        "ACCEPT_EULA": "Y",
        "PRIVACY_CONSENT": "N",
        "OMNI_KIT_ALLOW_ROOT": "1",
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
    })
    # ffmpeg is not in the Isaac image and the frames have to become a file.
    .apt_install("ffmpeg")
    .add_local_file(str(ISAAC6 / "capture_cognisom_frames.py"),
                    "/opt/cognisom/capture_cognisom_frames.py")
)

out_vol = modal.Volume.from_name("cognisom-isaac-out", create_if_missing=True)
cache_vol = modal.Volume.from_name("cognisom-isaac-cache", create_if_missing=True)
VOLS = {"/out": out_vol, "/cache": cache_vol}

GPU = "RTX-PRO-6000"


def sh(cmd: str, timeout: int = 600) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    print(out, flush=True)
    return out


def setup_caches() -> None:
    """Kit's caches live under HOME=/isaac-sim; point them at the volume.

    Shader compilation is the slow part of a cold boot -- it is why the
    capture script settles for 240 updates before its first frame. Keeping
    it on a volume is what makes the SECOND run fast, which is the whole
    point of iterating here.
    """
    for src, sub in (("/isaac-sim/.cache", "dotcache"),
                     ("/isaac-sim/.nv", "nv"),
                     ("/isaac-sim/.local", "local"),
                     ("/isaac-sim/kit/cache", "kitcache"),
                     ("/isaac-sim/.nvidia-omniverse", "omniverse")):
        dst = f"/cache/{sub}"
        sh(f"mkdir -p {dst}")
        if not pathlib.Path(src).is_symlink():
            sh(f"cp -an {src}/. {dst}/ 2>/dev/null; rm -rf {src}", timeout=1800)
        sh(f"ln -sfn {dst} {src}")


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=1800,
              volumes=VOLS)
def probe() -> str:
    """Cheapest possible question: does Kit start here, and how?

    Prints the GPU and driver, then lists what launchers the image
    actually ships. The capture script is an ``--exec`` script for Kit's
    own loop (it ends in ``asyncio.ensure_future``), so it needs a
    headless Kit launcher and NOT ``python.sh``. Which launcher that is
    has changed between Isaac releases, so it is read, never guessed.
    """
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version "
       "--format=csv,noheader")
    print("=== launchers in /isaac-sim ===", flush=True)
    sh("ls -1 /isaac-sim/*.sh 2>/dev/null")
    print("=== does a headless Kit come up? ===", flush=True)
    setup_caches()
    sh("ls -la /isaac-sim/ | head -30")
    return "probe done"


# The launcher is DISCOVERED, not hard-coded: the capture script is an
# ``--exec`` script for Kit's own event loop, so it needs a headless Kit
# launcher and not ``python.sh``, and the name of that launcher has moved
# between Isaac releases. A wrong guess exits 0 having rendered nothing,
# which is the failure this project has already shipped once.
LAUNCHER_CANDIDATES = (
    "/isaac-sim/runheadless.sh",
    "/isaac-sim/runheadless.native.sh",
    "/isaac-sim/isaac-sim.headless.native.sh",
    "/isaac-sim/runheadless.webrtc.sh",
)


def _find_launcher() -> str:
    for path in LAUNCHER_CANDIDATES:
        if pathlib.Path(path).exists():
            print(f"launcher: {path}", flush=True)
            return path
    listing = sh("ls -1 /isaac-sim/*.sh")
    raise SystemExit(
        "no known headless Kit launcher in /isaac-sim. What is there:\n"
        + listing)


def _render(stage_rel: str, width: int, height: int, settle: int,
            subframes: int, fps: int, every: int,
            gpu_label: str = "unrecorded") -> str:
    """Open the stage, step the timeline, write PNGs, encode an mp4."""
    stage = pathlib.Path("/out") / stage_rel
    if not stage.exists():
        raise SystemExit(
            f"no stage at {stage}. Put one there first:\n"
            f"  modal volume put cognisom-isaac-out <file>.usdc {stage_rel}")

    setup_caches()
    run_dir = pathlib.Path("/out") / time.strftime("rtx-%Y%m%d-%H%M%S")
    frames = run_dir / "frames"
    frames.mkdir(parents=True)
    out_vol.commit()

    env = {
        "COGNISOM_STAGE": str(stage),
        "COGNISOM_CAPTURE_DIR": str(frames),
        "COGNISOM_CAPTURE_SETTLE": str(settle),
        "COGNISOM_CAPTURE_SUBFRAMES": str(subframes),
        # The viewport is what capture_viewport_to_file reads. The
        # --/app/window/* flags below are kept because they are what the
        # shipped compose file passes, but they did NOT set the capture
        # size on 2026-12-14: a 1920x1080 request produced 1280x720.
        "COGNISOM_CAPTURE_WIDTH": str(width),
        "COGNISOM_CAPTURE_HEIGHT": str(height),
    }
    if every > 1:
        # The shipped stage authors 1681 time codes at 24 fps. Rendering
        # every one is the full-fidelity pass; a stride is for iterating
        # on lighting and framing without paying for all of them.
        env["COGNISOM_CAPTURE_EVERY"] = str(every)
    exports = " ".join(f'{k}="{v}"' for k, v in env.items())

    launcher = _find_launcher()
    cmd = (
        f"cd /isaac-sim && {exports} {launcher} "
        f"--/rtx/post/aa/op=4 --/rtx/post/dlss/execMode=2 "
        f"--/app/window/width={width} --/app/window/height={height} "
        f"--exec /opt/cognisom/capture_cognisom_frames.py 2>&1"
    )
    print(f"$ {cmd}", flush=True)

    t0 = time.monotonic()
    log = run_dir / "capture.log"
    distinct_line = ""
    with subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          bufsize=1) as p, open(log, "w") as fh:
        last = time.time()
        for line in p.stdout:
            if "Coding" in line:
                continue
            print(line, end="", flush=True)
            fh.write(line)
            if "DISTINCT" in line or "CAPTURE IS STATIC" in line:
                distinct_line += line
            if time.time() - last > 90:
                fh.flush()
                out_vol.commit()
                last = time.time()
        p.wait()
        rc = p.returncode
    render_s = time.monotonic() - t0

    n = len(list(frames.glob("frame_*.png")))
    print(f"exit {rc}; {n} PNGs in {render_s/60:.1f} min", flush=True)
    if n == 0:
        out_vol.commit()
        raise SystemExit(
            "the capture wrote NO frames. Exit code alone does not catch "
            f"this -- Kit exits 0 on a stage it never drew. See {log}.")

    mp4 = run_dir / "rtx_demo.mp4"
    # A stride renders 1/every of the frames, so encoding them at the
    # full rate plays the run back `every` times too fast. The capture
    # script states the requirement -- "1681 frames at 60 fps and 85
    # frames at 3 fps are both 28 seconds" -- and nothing was dividing
    # by it, so a stride silently changed the duration of the artifact
    # rather than just its cost. Floor at 1: ffmpeg rejects 0.
    encode_fps = max(1, round(fps / max(1, every)))
    sh(f"ffmpeg -y -framerate {encode_fps} -i {frames}/frame_%05d.png "
       f"-c:v libx264 -preset slow -crf 23 -pix_fmt yuv420p "
       f"-movflags +faststart {mp4}", timeout=3600)
    size_mb = mp4.stat().st_size / 1e6 if mp4.exists() else 0.0

    (run_dir / "render.json").write_text(
        '{\n'
        f'  "stage": "{stage_rel}",\n'
        f'  "gpu_requested": "{gpu_label}",\n'
        f'  "frames": {n},\n'
        f'  "capture_every": {every},\n'
        f'  "render_minutes": {render_s/60:.2f},\n'
        f'  "frames_per_second_rendered": {n/max(1e-6, render_s):.3f},\n'
        f'  "width": {width}, "height": {height},\n'
        f'  "capture_settle_updates": {settle},\n'
        f'  "capture_subframes": {subframes},\n'
        f'  "requested_fps": {fps},\n'
        f'  "encoded_fps": {encode_fps}, "mp4_mb": {size_mb:.2f}\n'
        '}\n')
    out_vol.commit()
    cache_vol.commit()
    return (f"{run_dir.name}: {n} frames, {render_s/60:.1f} min, "
            f"{size_mb:.2f} MB mp4. {distinct_line.strip()}")


@app.function(image=image, gpu="RTX-PRO-6000", cpu=8, memory=32768,
              timeout=8 * 3600, volumes=VOLS)
def render_pro6000(stage_rel: str, width: int, height: int, settle: int,
                   subframes: int, fps: int, every: int) -> str:
    return _render(stage_rel, width, height, settle, subframes, fps,
                   every, gpu_label="RTX-PRO-6000")


@app.function(image=image, gpu="L40S", cpu=8, memory=32768,
              timeout=8 * 3600, volumes=VOLS)
def render_l40s(stage_rel: str, width: int, height: int, settle: int,
                subframes: int, fps: int, every: int) -> str:
    return _render(stage_rel, width, height, settle, subframes, fps,
                   every, gpu_label="L40S")


@app.function(image=image, gpu="A10G", cpu=8, memory=32768,
              timeout=8 * 3600, volumes=VOLS)
def render_a10g(stage_rel: str, width: int, height: int, settle: int,
                subframes: int, fps: int, every: int) -> str:
    return _render(stage_rel, width, height, settle, subframes, fps,
                   every, gpu_label="A10G")


VARIANTS = {"RTX-PRO-6000": render_pro6000, "L40S": render_l40s,
            "A10G": render_a10g}


@app.local_entrypoint()
def main(stage: str = "stages/demo_run.usdc", gpu: str = GPU,
         width: int = 1920, height: int = 1080,
         settle: int = 240, subframes: int = 12, fps: int = 60,
         every: int = 1):
    fn = VARIANTS.get(gpu)
    if fn is None:
        raise SystemExit(
            f"--gpu must be one of {sorted(VARIANTS)}. The compute parts "
            "(A100/H100/H200/B200) have no RT cores and are slower here "
            "than an L4 despite costing more.")
    print(fn.remote(stage, width, height, settle, subframes, fps, every))


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=VOLS)
def encode(run: str, fps: int = 60, crf: int = 20) -> str:
    """Encode an already-rendered run's PNGs to mp4. No GPU.

    Separate from ``_render`` on purpose. Kit can hang in ``post_quit``
    after the last frame is written, and the render function waits on
    that process before reaching ffmpeg -- so a capture that printed
    ``DISTINCT 1681/1681`` could still leave no video. Encoding is pure
    CPU and depends on nothing but the frames being on the volume, so it
    belongs in its own call that cannot be held up by the renderer.
    """
    run_dir = pathlib.Path("/out") / run
    frames = run_dir / "frames"
    n = len(list(frames.glob("frame_*.png")))
    if not n:
        raise SystemExit(f"no frames under {frames}")
    mp4 = run_dir / "rtx_demo.mp4"
    sh(f"ffmpeg -y -loglevel error -framerate {fps} "
       f"-i {frames}/frame_%05d.png -c:v libx264 -preset slow -crf {crf} "
       f"-pix_fmt yuv420p -movflags +faststart {mp4}", timeout=3400)
    out_vol.commit()
    if not mp4.exists():
        raise SystemExit("ffmpeg produced no file")
    mb = mp4.stat().st_size / 1e6
    return f"{run}/rtx_demo.mp4  {n} frames @ {fps} fps  {mb:.2f} MB"
