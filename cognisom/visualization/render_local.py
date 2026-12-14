"""Render a USD stage locally, through Apple's ``usdrecord``.

The Bio-USD writer (``cognisom.biousd.standard.write``) authors geometry
and nothing else: no camera, no lights. Everything in this module exists
because of what Apple's renderer does with such a stage, and every rule
below was measured on this machine rather than reasoned about.

Why a wrapper at all
--------------------
``usdrecord`` reports success it has not achieved. Five distinct failure
modes exit 0:

===========================  ==========================================
missing output directory     no file written, nothing on stderr
unknown output extension     no file written, nothing on stderr
``--disableGpu``             no file written ("No renderer plugins
                             found!"); there is no CPU path here
an empty stage               a valid PNG, one unique pixel, all alpha 0
a ``--camera`` that misses    a real image, silently **auto-framed**
===========================  ==========================================

Only a missing input stage (exit 1) and an invalid ``--renderer``
(exit 105) are reported honestly. So the exit code is never the test:
:func:`render` checks that the file exists, opens, and has drawn pixels.

The camera miss is the worst of the five because the image looks fine.
``--camera /World/NoSuchCam``, a path that exists but is not a camera,
and the right name in the wrong case all exit 0, print nothing, and
return the auto-framed image bit-identical to passing no camera at all.
:func:`render` therefore resolves the camera prim with ``pxr`` *before*
invoking the binary and refuses rather than shelling out.

Why the camera must be shared
-----------------------------
``usdrecord`` auto-frames a stage that has no camera, fitting the view
to that stage's own bounds. Two stages with different content are then
framed differently, and a before/after pair is silently non-comparable.
Measured on a 600 px render of a 512-cell block: adding 50 cells 500 um
away moved the shared block's centroid 228 px (38% of the width) and
shrank it 3.2x, so the worst corner moved 402 px (67%). A 55 um nudge --
half the block's own width -- already moved it 21.7 px.

The drift is a zoom *and* a translate, so no crop or post-hoc
registration can repair a pair taken that way; the two images sample the
subject at different pixel densities. This is why :func:`shared_camera`
authors one camera into *every* stage of a comparison in a single call,
from the union of their bounds, instead of offering a per-stage helper
that a caller could use inconsistently. With it, the shared block's
bounding box was pixel-identical at every offset from 0 to 5000 um.

Two ways a frame goes blank without saying so
---------------------------------------------
1. **A degenerate look-at.** ``Gf.Matrix4d.SetLookAt`` returns garbage
   when the view direction is parallel to the up vector, and the render
   is empty. Already known at ``exporters.py`` (which picks another up);
   *not* handled by ``interaction_usd.author_event_camera``, which
   hardcodes ``up=(0,0,1)`` whatever the stage declares. Bio-USD stages
   declare ``upAxis = "Y"``, so a camera placed on +Y degenerates.
   :func:`author_camera` reads the stage's own up axis and refuses an
   eye within ``_MIN_UP_ANGLE_DEG`` of it.

2. **Curves seen end-on.** ``BasisCurves`` widths are ignored at the
   default ``--complexity low`` (a 2 um and a 40 um capillary render
   byte-identical 1-2 px hairlines). At ``medium`` and ``high`` the
   widths are honoured -- and a vessel lattice viewed down its own axis
   then covers *exactly zero* pixels. Measured on 20 capillaries along
   Z: ``low`` 0.85%, ``medium`` 0, ``high`` 0, ``veryhigh`` 9.1%. The
   same vessels viewed broadside: 6.3 / 35.3 / 35.3 / 35.4%.

Nothing here tries to make every case work. The contract is that a case
which does not work is *loud*: :func:`render` raises on a blank frame.

Why there are no lights
-----------------------
``usdrecord`` supplies a camera-attached headlight that cannot be turned
off -- ``--disableCameraLight`` is a no-op on this build, byte-identical
output. An unlit Bio-USD stage renders at mean drawn luminance 111.58,
and a DistantLight at intensity 1.0 renders at 111.581: lights are
additive on top of an un-suppressible floor, so the feared "renders fine
until someone adds a light, then goes dark" regression cannot happen.
The hazard runs the other way -- a DomeLight at intensity 1.0 pushes
luminance to 171 and merges distinct hues (405 unique quantised colours
down to 168). So this module authors no lights, and unlit is also the
variant where ``displayColor`` reaches the pixels most faithfully.

What cannot be done here
------------------------
``-r/--renderer`` accepts only ``Storm``; ``hdRealityKit`` is rejected at
argument parse even though it registers a plugin on disk. There is no
renderer knob worth exposing and no renderer-matrix test worth writing.
``--disableGpu`` writes no file, so where there is no GPU a render test
must **skip**, not fall back.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

try:
    from pxr import Gf, Usd, UsdGeom
    USD_AVAILABLE = True
except ImportError:  # pragma: no cover - machines without usd-core
    Gf = Usd = UsdGeom = None  # type: ignore[assignment]
    USD_AVAILABLE = False


#: Searched in order. Apple ships the renderer at the absolute path; a
#: ``usdrecord`` on PATH (a pip or build-tree one) is accepted after it.
USDRECORD_CANDIDATES: Tuple[str, ...] = ("/usr/bin/usdrecord", "usdrecord")

#: The one stderr line every successful render emits. Anything else is
#: worth surfacing -- in particular "Targeted prototype was not found",
#: which is the only real warning measured.
OCIO_NOTICE = "[OpenColorIO Info]: Color management disabled."

#: Extensions ``usdrecord`` recognises. A path with no extension, or an
#: unknown one, writes nothing and still exits 0.
RASTER_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff", ".bmp"})

#: How close the eye may come to the stage's up axis before the look-at
#: degenerates. The failure is abrupt, not gradual, so this is a guard
#: rail rather than a tuned value.
_MIN_UP_ANGLE_DEG = 5.0

#: usdrecord's own default is ``low``, which ignores BasisCurves widths.
#: ``high`` honours them at ~12% more wall time on an instanced stage.
DEFAULT_COMPLEXITY = "high"

#: A three-quarter view. Measured as the best of four angles for a
#: vessels-only stage (15.9% coverage at ``high``, against 0 for two of
#: the others), and it cannot degenerate against either up axis.
DEFAULT_AZIMUTH_DEG = 45.0
DEFAULT_ELEVATION_DEG = 30.0

DEFAULT_CAMERA_PATH = "/World/Cameras/RenderCam"

#: Storm's aperture default makes the frame height depend on the camera,
#: not on ``--imageWidth``. Authoring both apertures pins the aspect, so
#: a comparison pair cannot come back at two different resolutions.
_APERTURE = 20.955


class RenderError(RuntimeError):
    """A render that did not produce a usable image.

    Raised for every one of the exit-0 failures listed in the module
    docstring, so that a caller sees a failure where ``usdrecord`` saw
    success.
    """


def _require_usd() -> None:
    if not USD_AVAILABLE:  # pragma: no cover
        raise RuntimeError(
            "OpenUSD (usd-core) is required to author a render camera. "
            "pip install usd-core"
        )


# ── The binary ───────────────────────────────────────────────────────

def find_usdrecord() -> Optional[str]:
    """The renderer, or ``None`` where there is none.

    ``None`` means *skip*, never *fail*: a machine without Apple's USD
    tools is not a machine where the render is wrong.
    """
    for candidate in USDRECORD_CANDIDATES:
        if os.path.isabs(candidate):
            if os.path.exists(candidate):
                return candidate
        else:
            found = shutil.which(candidate)
            if found:
                return found
    return None


def usdrecord_version(exe: Optional[str] = None) -> Optional[str]:
    """``usdrecord --version``, verbatim, or ``None``.

    Worth recording beside any measurement: this binary self-reports as
    ``Apple USD Tools (0.25.11)`` while ``otool -L`` gives its USD dylib
    a Mach-O current version of ``24.1.32``. The two numbers have not
    been reconciled -- the dylib lives in the dyld shared cache, so
    there is no ``PXR_VERSION`` on disk to settle it -- so neither
    should be quoted as "the USD version" without that caveat.
    """
    exe = exe or find_usdrecord()
    if exe is None:
        return None
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True,
                              text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    return (proc.stdout or proc.stderr or "").strip() or None


# ── Bounds ───────────────────────────────────────────────────────────

def _open(stage_or_path: Any):
    _require_usd()
    if isinstance(stage_or_path, (str, Path)):
        stage = Usd.Stage.Open(str(stage_or_path))
        if stage is None:
            raise RenderError(f"not a USD stage: {stage_or_path}")
        return stage
    return stage_or_path


def stage_bounds(stage_or_path: Any) -> Tuple[Tuple[float, float, float],
                                              Tuple[float, float, float]]:
    """World-space ``(min, max)`` of everything drawable on the stage.

    Both prim types the Bio-USD writer emits resolve here: the writer
    authors ``extent`` on the PointInstancer, and ``BBoxCache`` computes
    the BasisCurves from their points.
    """
    stage = _open(stage_or_path)
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
    )
    rng = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    if rng.IsEmpty():
        raise RenderError(
            f"stage has no drawable geometry, so it cannot be framed: "
            f"{getattr(stage.GetRootLayer(), 'identifier', stage_or_path)}"
        )
    lo, hi = rng.GetMin(), rng.GetMax()
    return ((float(lo[0]), float(lo[1]), float(lo[2])),
            (float(hi[0]), float(hi[1]), float(hi[2])))


def union_bounds(stages: Iterable[Any]) -> Tuple[Tuple[float, float, float],
                                                 Tuple[float, float, float]]:
    """The box containing every stage's geometry.

    This is what makes a comparison honest. Framing each stage on its own
    bounds is the defect; framing all of them on the union means the
    shared geometry lands on the same pixels in every image.
    """
    boxes = [stage_bounds(s) for s in stages]
    if not boxes:
        raise RenderError("union_bounds needs at least one stage")
    lo = tuple(min(b[0][i] for b in boxes) for i in range(3))
    hi = tuple(max(b[1][i] for b in boxes) for i in range(3))
    return lo, hi  # type: ignore[return-value]


def _centre_and_radius(bounds) -> Tuple[Tuple[float, float, float], float]:
    lo, hi = bounds
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
    diag = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))
    return centre, max(diag / 2.0, 1e-3)  # type: ignore[return-value]


# ── The camera ───────────────────────────────────────────────────────

def _up_vector(stage) -> Tuple[float, float, float]:
    """The stage's declared up axis, not an assumed one.

    Bio-USD stages declare ``upAxis = "Y"``. Hardcoding Z-up -- which the
    one pre-existing camera helper does -- both tips the scene on its
    side and puts the eye on a collision course with the degenerate
    look-at when elevation is high.
    """
    axis = UsdGeom.GetStageUpAxis(stage)
    return (0.0, 0.0, 1.0) if axis == UsdGeom.Tokens.z else (0.0, 1.0, 0.0)


def _eye(centre, radius, up, azimuth_deg, elevation_deg, focal_length,
         distance_scale):
    """Place the eye in the plane that treats ``up`` as up.

    Azimuth sweeps around the up axis; elevation lifts towards it. Doing
    this relative to the stage's up axis -- rather than always in Z --
    is what keeps the same (azimuth, elevation) meaning the same thing on
    a Y-up and a Z-up stage.
    """
    half_fov = math.atan((_APERTURE / 2.0) / float(focal_length))
    needed = radius / max(1e-6, math.sin(half_fov))
    distance = max(radius * float(distance_scale), needed * 1.05)

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    # Basis: `up`, and two axes orthogonal to it.
    u = np.asarray(up, dtype=float)
    u = u / np.linalg.norm(u)
    seed = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a = np.cross(u, seed)
    a = a / np.linalg.norm(a)
    b = np.cross(u, a)
    offset = (math.cos(el) * math.cos(az) * a
              + math.cos(el) * math.sin(az) * b
              + math.sin(el) * u)
    eye = np.asarray(centre, dtype=float) + offset * distance
    return eye, distance, offset


def author_camera(
    stage_or_path: Any,
    bounds=None,
    *,
    path: str = DEFAULT_CAMERA_PATH,
    azimuth_deg: float = DEFAULT_AZIMUTH_DEG,
    elevation_deg: float = DEFAULT_ELEVATION_DEG,
    focal_length: float = 35.0,
    aspect: float = 1.0,
    distance_scale: float = 2.5,
    save: bool = True,
) -> Dict[str, Any]:
    """Author one camera onto ``stage_or_path`` and return its parameters.

    ``bounds`` defaults to this stage's own bounds, which is right for a
    single image and **wrong for a comparison** -- use
    :func:`shared_camera` for that, which is why this function does not
    try to be convenient about it.

    Both apertures are authored so the frame aspect is a property of the
    camera rather than of ``--imageWidth``, which sets the width only.
    """
    _require_usd()
    stage = _open(stage_or_path)
    bounds = bounds if bounds is not None else stage_bounds(stage)
    centre, radius = _centre_and_radius(bounds)
    up = _up_vector(stage)

    eye, distance, offset = _eye(centre, radius, up, azimuth_deg,
                                 elevation_deg, focal_length, distance_scale)

    cos_to_up = abs(float(np.dot(offset / np.linalg.norm(offset),
                                 np.asarray(up, dtype=float))))
    angle_to_up = math.degrees(math.acos(min(1.0, cos_to_up)))
    if angle_to_up < _MIN_UP_ANGLE_DEG:
        raise RenderError(
            f"the eye is {angle_to_up:.2f} deg from the stage's up axis "
            f"{up}, and Gf.Matrix4d.SetLookAt degenerates to garbage when "
            f"the view direction is parallel to up -- the render would be "
            f"an empty frame that exits 0. Lower elevation_deg below "
            f"{90.0 - _MIN_UP_ANGLE_DEG:g}."
        )

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr().Set(float(focal_length))
    cam.CreateHorizontalApertureAttr().Set(_APERTURE)
    cam.CreateVerticalApertureAttr().Set(_APERTURE / float(aspect))
    # Tight clipping: a near plane at 0.1 against a far plane in the tens
    # of thousands spends the whole depth buffer on empty space.
    cam.CreateClippingRangeAttr().Set(
        Gf.Vec2f(float(distance * 0.01), float(distance * 13.0)))

    view = Gf.Matrix4d(1.0)
    view.SetLookAt(Gf.Vec3d(*(float(v) for v in eye)),
                   Gf.Vec3d(*(float(v) for v in centre)),
                   Gf.Vec3d(*(float(v) for v in up)))
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view.GetInverse())

    if save:
        stage.GetRootLayer().Save()

    return {
        "path": path,
        "eye": tuple(float(v) for v in eye),
        "centre": tuple(float(v) for v in centre),
        "radius": float(radius),
        "distance": float(distance),
        "up": up,
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "angle_to_up_deg": float(angle_to_up),
        "aspect": float(aspect),
        "focal_length": float(focal_length),
        "bounds": bounds,
    }


def shared_camera(
    stage_paths: Sequence[Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Author the *same* camera onto every stage of a comparison.

    The union of all the stages' bounds is computed first, then one
    camera is authored from it into each stage. Taking the whole set in
    one call is the point: there is no ordering of per-stage calls that a
    caller could get wrong, and no "small enough" bounds difference to
    wave through -- a 5% change in bounds already moved the shared
    subject 3.6% of the frame width.

    Returns the camera parameters, plus ``per_stage`` so a caller can
    assert the authored transforms really are identical.
    """
    _require_usd()
    if len(stage_paths) < 1:
        raise RenderError("shared_camera needs at least one stage")

    stages = [_open(p) for p in stage_paths]
    bounds = union_bounds(stages)

    up_axes = {str(UsdGeom.GetStageUpAxis(s)) for s in stages}
    if len(up_axes) > 1:
        raise RenderError(
            f"these stages declare different up axes ({sorted(up_axes)}), so "
            "one camera cannot frame them comparably. Re-author them with the "
            "same up_axis."
        )

    results = []
    for stage in stages:
        results.append(author_camera(stage, bounds, **kwargs))

    transforms = []
    for stage, info in zip(stages, results):
        prim = stage.GetPrimAtPath(info["path"])
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        transforms.append(tuple(
            round(float(v), 9)
            for row in ops[0].Get() for v in row
        ) if ops else None)

    if len(set(transforms)) != 1:
        raise RenderError(  # pragma: no cover - guards an internal slip
            "shared_camera authored differing transforms, which would make "
            f"the renders non-comparable: {transforms}"
        )

    head = dict(results[0])
    head["per_stage"] = [
        {"stage": str(getattr(s.GetRootLayer(), "identifier", p)),
         "transform": t}
        for s, p, t in zip(stages, stage_paths, transforms)
    ]
    head["n_stages"] = len(stages)
    head["bounds"] = bounds
    return head


# ── The image ────────────────────────────────────────────────────────

def coverage(png_path: Any) -> Dict[str, Any]:
    """What a rendered frame actually contains.

    The background is transparent RGBA ``(0, 0, 0, 0)``, so coverage is
    read off the **alpha** channel. A luminance test would read the
    background as black and call a blank frame "dark but fine".

    ``drawn_bbox`` is the box of drawn pixels. Comparisons should assert
    on it rather than on a centroid: with a correct shared camera the
    bounding box of shared geometry was pixel-identical at every offset
    tested, while its centroid still moved several pixels as new content
    occluded some of it. A centroid test would be flaky by design.
    """
    from PIL import Image  # local: Pillow is only needed to inspect output

    path = Path(png_path)
    if not path.exists():
        raise RenderError(f"no image at {path}")
    arr = np.asarray(Image.open(str(path)).convert("RGBA"))
    alpha = arr[..., 3]
    drawn = alpha > 0
    n_drawn = int(drawn.sum())

    if n_drawn:
        rows = np.flatnonzero(drawn.any(axis=1))
        cols = np.flatnonzero(drawn.any(axis=0))
        bbox = (int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1]))
        rgb = arr[..., :3][drawn].astype(float)
        luminance = float((rgb @ (0.2126, 0.7152, 0.0722)).mean())
    else:
        bbox, luminance = None, 0.0

    return {
        "path": str(path),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "drawn_px": n_drawn,
        "drawn_fraction": float(drawn.mean()),
        "unique_px": int(len(np.unique(arr.reshape(-1, 4), axis=0))),
        "drawn_bbox": bbox,
        "mean_drawn_luminance": luminance,
    }


def _validate_camera(stage, camera_path: str) -> None:
    """Resolve the camera before the binary gets a chance to ignore it.

    A ``--camera`` that does not resolve exits 0 and returns the
    auto-framed image, bit-identical to passing no camera. Nothing in
    usdrecord's output distinguishes it, so the check has to happen here
    or not at all.
    """
    prim = stage.GetPrimAtPath(camera_path)
    if not prim or not prim.IsValid():
        cameras = [str(p.GetPath()) for p in stage.Traverse()
                   if UsdGeom.Camera(p)]
        raise RenderError(
            f"no prim at {camera_path!r}; usdrecord would silently auto-frame "
            f"instead of telling you. Cameras on this stage: "
            f"{cameras or 'none'}"
        )
    if not UsdGeom.Camera(prim):
        raise RenderError(
            f"{camera_path!r} is a {prim.GetTypeName()!r}, not a Camera; "
            "usdrecord would silently auto-frame instead of failing."
        )


def render(
    usda: Any,
    png: Any,
    *,
    camera: Optional[str] = DEFAULT_CAMERA_PATH,
    width: int = 960,
    complexity: str = DEFAULT_COMPLEXITY,
    require_drawn: bool = True,
    min_drawn_fraction: float = 0.0,
    timeout: int = 600,
) -> Dict[str, Any]:
    """Render one frame and verify that it is really there.

    ``camera`` must name a ``UsdGeom.Camera`` on the stage; it is
    resolved here first. Pass ``camera=None`` to deliberately auto-frame,
    which is fine for a one-off look and never fine for a comparison.

    No ``-f`` is passed and the output path carries no ``####``
    placeholder: that combination renders the earliest time code, and is
    the only form that reliably yields one correctly named file. (With a
    placeholder, the frame number goes through what behaves like a ``%g``
    conversion whose precision comes from the hashes *after* the dot, so
    ``r.####.png`` collapses frames 12, 13 and 14 onto ``r.1e+01.png``.)

    Raises :class:`RenderError` rather than returning a report when the
    image is missing or blank, because every such case exits 0.
    """
    exe = find_usdrecord()
    if exe is None:
        raise RenderError(
            "no usdrecord on this machine. Callers that can skip should "
            "check find_usdrecord() first: an absent renderer is not a "
            "failed render."
        )

    src, out = Path(usda), Path(png)
    if not src.exists():
        raise RenderError(f"no stage at {src}")
    if out.suffix.lower() not in RASTER_SUFFIXES:
        raise RenderError(
            f"{out.name!r} has no extension usdrecord recognises; it would "
            f"write nothing and exit 0. Use one of "
            f"{sorted(RASTER_SUFFIXES)}."
        )
    if "#" in out.name:
        raise RenderError(
            f"{out.name!r} contains a '#' placeholder. render() does a single "
            "frame and must not use one: the frame number is formatted with "
            "what behaves like %g, so distinct frames collapse onto one file."
        )
    # usdrecord will not create the directory and will not say so.
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    if camera is not None:
        _validate_camera(_open(src), camera)

    cmd = [exe, "--imageWidth", str(int(width)), "--complexity", str(complexity)]
    if camera is not None:
        cmd += ["--camera", camera]
    cmd += [str(src), str(out)]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    stderr = (proc.stderr or "").strip()
    unexpected = [line for line in stderr.splitlines()
                  if line.strip() and OCIO_NOTICE not in line]

    if not out.exists():
        raise RenderError(
            f"usdrecord exited {proc.returncode} and wrote no file. "
            f"cmd: {' '.join(cmd)}\nstderr: {stderr[-600:]}"
        )

    report = coverage(out)
    report.update({
        "exe": exe,
        "returncode": proc.returncode,
        "command": cmd,
        "complexity": str(complexity),
        "camera": camera,
        "stderr_unexpected": unexpected,
    })

    if require_drawn and report["drawn_px"] == 0:
        raise RenderError(
            f"usdrecord exited {proc.returncode} and wrote a blank frame "
            f"({report['width']}x{report['height']}, {report['unique_px']} "
            f"unique pixel(s), every pixel transparent). Two measured causes: "
            f"a look-at degenerate against the stage's up axis, and "
            f"BasisCurves seen end-on at --complexity {complexity!r} "
            f"(vessels along the view axis cover exactly zero pixels at "
            f"'medium' and 'high'). cmd: {' '.join(cmd)}"
        )
    if report["drawn_fraction"] < float(min_drawn_fraction):
        raise RenderError(
            f"only {report['drawn_fraction']:.4%} of the frame was drawn, "
            f"below the required {float(min_drawn_fraction):.4%}. "
            f"cmd: {' '.join(cmd)}"
        )

    if unexpected:
        log.warning("usdrecord said more than the OCIO notice: %s", unexpected)

    return report


def render_comparison(
    stages: Sequence[Any],
    out_dir: Any,
    *,
    names: Optional[Sequence[str]] = None,
    width: int = 960,
    complexity: str = DEFAULT_COMPLEXITY,
    camera_path: str = DEFAULT_CAMERA_PATH,
    require_same_framing: bool = True,
    **camera_kwargs: Any,
) -> Dict[str, Any]:
    """Render several stages so that the images are actually comparable.

    Authors one shared camera across all of them, renders each, and --
    unless told not to -- checks that the frames came back the same size.
    A caller cannot obtain an unanchored pair from this function, which
    is the whole reason it exists rather than leaving callers to pair up
    :func:`author_camera` and :func:`render` themselves.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(s) for s in stages]
    names = list(names) if names else [p.stem for p in paths]
    if len(names) != len(paths):
        raise RenderError("names and stages must be the same length")

    cam = shared_camera(paths, path=camera_path, **camera_kwargs)

    frames = []
    for name, path in zip(names, paths):
        frames.append(render(path, out / f"{name}.png", camera=camera_path,
                             width=width, complexity=complexity))

    sizes = {(f["width"], f["height"]) for f in frames}
    if require_same_framing and len(sizes) != 1:
        raise RenderError(
            f"these renders came back at different sizes {sorted(sizes)}, so "
            "they cannot be compared pixel for pixel."
        )

    return {"camera": cam, "frames": frames,
            "names": names, "size": sorted(sizes)[0] if sizes else None}
