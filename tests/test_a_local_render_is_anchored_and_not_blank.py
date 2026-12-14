"""The local render path lies about success, so these tests check the pixels.

Apple's ``usdrecord`` exits 0 in five measured failure modes: a missing
output directory, an unknown output extension, ``--disableGpu``, an empty
stage, and a ``--camera`` that does not resolve. Four of those write no
file at all; the fifth writes a real image that is **silently
auto-framed**, which is the dangerous one because it looks fine.

So nothing here asserts on an exit code. Every test asserts on the file
and its pixels, through :mod:`cognisom.visualization.render_local`.

Two things these tests exist to stop
------------------------------------
**A non-comparable pair.** ``usdrecord`` frames a camera-less stage to
that stage's own bounds, so a before/after pair taken without a shared
camera samples the subject at two different scales. Measured on a 600 px
render: adding content 500 um away moved the shared subject 38% of the
frame width and shrank it 3.2x. ``test_auto_framing_really_does_drift``
pins that the effect is real, so that the shared-camera tests beside it
are guarding something rather than decorating it.

**A silently blank frame.** Two mechanisms produce one, neither of which
reports anything: a look-at that degenerates against the stage's up axis,
and ``BasisCurves`` seen end-on at ``--complexity medium`` or ``high``.
Both are reproduced here.

The vessel blindness that shapes these tests
--------------------------------------------
A cells+vessels render **cannot** tell you the vessels drew. Measured at
``--complexity low``, a cells-only stage and the same stage plus 20
capillaries have a drawn-pixel fraction identical to five decimal places
-- the vessels contribute exactly nothing to coverage, because the cells
swamp them. A coverage assertion on a combined stage would pass with the
vasculature entirely missing, which is a guard that cannot fail.
``test_a_combined_render_cannot_see_its_own_vessels`` pins that fact, and
it is why ``test_vessels_render_when_rendered_alone`` renders them alone.

Skip, do not fail, where there is no renderer
---------------------------------------------
``usdrecord`` ships with macOS; there is no CPU fallback
(``--disableGpu`` writes no file). A machine without it is not a machine
where the render is wrong, so the whole module skips. A machine *with*
it that draws the wrong thing is a failure.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cognisom.biousd.standard.write import write_cells, write_vessels
from cognisom.visualization import render_local as rl

pytestmark = pytest.mark.skipif(
    rl.find_usdrecord() is None,
    reason="no usdrecord on this machine; an absent renderer is not a failure",
)

pxr = pytest.importorskip("pxr", reason="usd-core not installed")
pytest.importorskip("PIL.Image", reason="Pillow not installed")

from pxr import Usd, UsdGeom  # noqa: E402  (after the importorskip)


# ── Fixtures: stages built here, never from a simulation run ─────────

class _Cell:
    """The attribute names the writer actually reads.

    ``scale_um`` is the instance diameter -- a ``radius`` attribute is
    silently ignored and the cell falls back to 10 um, which is the kind
    of thing that only shows up when you measure the pixels.
    """

    def __init__(self, position, color=None, scale_um=10.0):
        self.position = position
        self.scale_um = scale_um
        self.cell_type = "normal"
        self.id = id(self)
        if color is not None:
            self.color = color


def _block(n_side=10, pitch=11.0, origin=(0.0, 0.0, 0.0), color=(0.1, 0.6, 0.8)):
    return [_Cell((origin[0] + x * pitch, origin[1] + y * pitch,
                   origin[2] + z * pitch), color=color)
            for x in range(n_side) for y in range(n_side) for z in range(n_side)]


def _capillaries(n=20, span=100.0, axis="x"):
    out = []
    for i in range(n):
        a, b = (i % 5) * 25.0, (i // 5) * 25.0
        if axis == "x":
            start, end = (0.0, a, b), (span, a, b)
        else:
            start, end = (a, b, 0.0), (a, b, span)
        out.append({"id": i, "type": "capillary", "start": start, "end": end,
                    "oxygen": 100.0, "exchange_radius": 50.0})
    return out


@pytest.fixture
def cells_stage(tmp_path):
    path = tmp_path / "cells.usda"
    write_cells(str(path), _block())
    return path


# ── The renderer is there, and says what it is ───────────────────────

def test_the_renderer_reports_a_version():
    """Recorded, not pinned.

    This binary self-reports ``Apple USD Tools (0.25.11)`` while its USD
    dylib carries a Mach-O current version of ``24.1.32``, and the dylib
    lives in the dyld shared cache so there is no ``PXR_VERSION`` on disk
    to reconcile them. Pinning either number would be pinning a string
    whose meaning is unsettled; asserting it exists is the honest test.
    """
    version = rl.usdrecord_version()
    assert version, "usdrecord did not report a version"


# ── E: what 26.11 authors, 25.11 draws ───────────────────────────────

def test_a_stage_authored_by_this_usd_core_renders(cells_stage, tmp_path):
    """The version-skew test: author with usd-core, draw with Apple's.

    The repo authors through ``usd-core`` (26.11 at the time of writing)
    and renders through Apple's older toolchain. This is the end-to-end
    check that the skew costs us nothing for our own content.
    """
    assert Usd.GetVersion() >= (0, 24, 0)
    rl.author_camera(cells_stage)
    report = rl.render(cells_stage, tmp_path / "out.png", width=320)

    assert report["drawn_px"] > 0
    assert report["drawn_fraction"] > 0.05, (
        f"a solid 1000-cell block covered only {report['drawn_fraction']:.3%} "
        "of the frame, which is not a block")
    assert not report["stderr_unexpected"], (
        f"usdrecord said more than its OpenColorIO notice: "
        f"{report['stderr_unexpected']}")


def test_per_instance_colour_survives_the_toolchain(tmp_path):
    """``displayColor`` must reach the pixels, or colour means nothing.

    The writer authors ``displayColor`` only when *every* cell carries a
    ``.color``; ``colour_by=`` writes metadata and colours nothing. So
    this also guards the thing that misled me once: a stage can be
    "coloured by oxygen" and render uniformly grey.
    """
    red = _block(n_side=6, color=(0.9, 0.05, 0.05))
    blue = _block(n_side=6, origin=(80.0, 0.0, 0.0), color=(0.05, 0.05, 0.9))
    path = tmp_path / "split.usda"
    write_cells(str(path), red + blue)
    assert "displayColor" in path.read_text(), (
        "the writer did not author displayColor, so this test would be "
        "measuring the default material rather than our colour")

    rl.author_camera(path)
    rl.render(path, tmp_path / "split.png", width=400)

    from PIL import Image
    arr = np.asarray(Image.open(str(tmp_path / "split.png")).convert("RGBA"))
    drawn = arr[..., 3] > 0
    rgb = arr[..., :3][drawn].astype(int)
    reddish = int(((rgb[:, 0] - rgb[:, 2]) > 60).sum())
    bluish = int(((rgb[:, 2] - rgb[:, 0]) > 60).sum())
    assert reddish > 100 and bluish > 100, (
        f"expected both a red and a blue population in the frame, got "
        f"{reddish} reddish and {bluish} bluish pixels -- per-instance "
        "displayColor did not survive to the image")


# ── B: the five exit-0 lies ──────────────────────────────────────────

def test_a_camera_that_does_not_resolve_is_refused(cells_stage, tmp_path):
    """The worst of the five, because the image looks fine.

    ``--camera /World/NoSuchCam`` exits 0, prints nothing, and returns
    the auto-framed image bit-identical to passing no camera. Nothing in
    usdrecord's output distinguishes it, so it has to be caught before
    the binary runs.
    """
    rl.author_camera(cells_stage)
    with pytest.raises(rl.RenderError, match="auto-frame"):
        rl.render(cells_stage, tmp_path / "a.png", camera="/World/NoSuchCam")


def test_a_prim_that_is_not_a_camera_is_refused(cells_stage, tmp_path):
    with pytest.raises(rl.RenderError, match="not a Camera"):
        rl.render(cells_stage, tmp_path / "b.png", camera="/World/Cells")


def test_the_camera_name_is_case_sensitive(cells_stage, tmp_path):
    """Measured: the right name in the wrong case falls back silently."""
    info = rl.author_camera(cells_stage)
    with pytest.raises(rl.RenderError):
        rl.render(cells_stage, tmp_path / "c.png", camera=info["path"].lower())


def test_an_output_path_without_a_known_extension_is_refused(cells_stage, tmp_path):
    """usdrecord writes nothing and exits 0 for an unknown extension."""
    rl.author_camera(cells_stage)
    with pytest.raises(rl.RenderError, match="extension"):
        rl.render(cells_stage, tmp_path / "noext", camera=None)


def test_a_frame_placeholder_is_refused_for_a_single_render(cells_stage, tmp_path):
    """``####`` formats the frame with what behaves like ``%g``.

    Frames 12, 13 and 14 all become ``1e+01`` and overwrite each other.
    A single-frame render must not use the placeholder at all.
    """
    rl.author_camera(cells_stage)
    with pytest.raises(rl.RenderError, match="placeholder"):
        rl.render(cells_stage, tmp_path / "f.####.png", camera=None)


def test_a_missing_output_directory_is_created_not_silently_skipped(
        cells_stage, tmp_path):
    """usdrecord will not create it, will not write, and will not say so."""
    rl.author_camera(cells_stage)
    nested = tmp_path / "does" / "not" / "exist" / "out.png"
    report = rl.render(cells_stage, nested, width=200)
    assert nested.exists() and report["drawn_px"] > 0


# ── B: a blank frame must raise ──────────────────────────────────────

def test_end_on_vessels_render_blank_and_that_raises(tmp_path):
    """The second silent-blank mechanism, reproduced.

    ``BasisCurves`` widths are ignored at ``--complexity low`` (so a 2 um
    and a 40 um capillary draw the same hairline) and *honoured* at
    ``medium`` and above -- at which point a lattice viewed down its own
    axis covers exactly zero pixels. Measured on 20 capillaries along Z,
    auto-framed: low 0.85%, medium 0, high 0, veryhigh 9.1%.

    The point of the test is not that this geometry is unusual. It is
    that usdrecord reports success for it.
    """
    path = tmp_path / "endon.usda"
    write_vessels(str(path), _capillaries(axis="z"))

    low = rl.render(path, tmp_path / "low.png", camera=None,
                    width=400, complexity="low")
    assert low["drawn_px"] > 0, "the low-complexity control drew nothing"

    for complexity in ("medium", "high"):
        with pytest.raises(rl.RenderError, match="blank frame"):
            rl.render(path, tmp_path / f"{complexity}.png", camera=None,
                      width=400, complexity=complexity)


def test_a_caller_can_opt_out_of_the_blank_check(tmp_path):
    """``require_drawn=False`` returns the report instead of raising.

    Without this the blank-frame guard could not itself be measured.
    """
    path = tmp_path / "endon.usda"
    write_vessels(str(path), _capillaries(axis="z"))
    report = rl.render(path, tmp_path / "blank.png", camera=None, width=400,
                       complexity="high", require_drawn=False)
    assert report["drawn_px"] == 0 and report["unique_px"] == 1


def test_a_degenerate_look_at_is_refused_before_rendering(cells_stage):
    """Up-parallel view directions make ``SetLookAt`` return garbage.

    Bio-USD stages declare ``upAxis = "Y"``, so an eye lifted onto +Y
    degenerates. Caught when the camera is authored, not after a blank
    image comes back.
    """
    for elevation in (90.0, 88.0, -90.0):
        with pytest.raises(rl.RenderError, match="up axis"):
            rl.author_camera(cells_stage, elevation_deg=elevation, save=False)


def test_an_empty_stage_cannot_be_framed(tmp_path):
    """An empty stage renders a valid, entirely transparent PNG."""
    path = tmp_path / "empty.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World")
    stage.GetRootLayer().Save()
    with pytest.raises(rl.RenderError, match="no drawable geometry"):
        rl.stage_bounds(path)


# ── B: the shared camera ─────────────────────────────────────────────

def test_auto_framing_really_does_drift(tmp_path):
    """The defect the shared camera exists to prevent.

    If this ever stops failing to stay put -- that is, if auto-framing
    becomes stable -- the shared-camera machinery is no longer earning
    its place, and this test says so by failing.

    A loose floor is asserted (5% of frame width) with the measured value
    in the message, because the exact drift depends on how much extra
    content is added and is not a property worth pinning.
    """
    near = tmp_path / "near.usda"
    far = tmp_path / "far.usda"
    shared = _block(n_side=8)
    write_cells(str(near), shared)
    write_cells(str(far), shared + _block(n_side=3, origin=(500.0, 0.0, 0.0)))

    width = 500
    a = rl.render(near, tmp_path / "near.png", camera=None, width=width)
    b = rl.render(far, tmp_path / "far.png", camera=None, width=width)

    # Compare the shared block's own footprint. The far block is off to
    # one side, so the *left* edge and the *height* of the drawn region
    # both belong to the shared block in each image.
    ha = a["drawn_bbox"][1] - a["drawn_bbox"][0]
    hb = b["drawn_bbox"][1] - b["drawn_bbox"][0]
    drift = abs(ha - hb) / float(width)
    assert drift > 0.05, (
        f"auto-framing put the shared block at the same scale in both "
        f"images (heights {ha} and {hb} px, {drift:.2%} of width). Either "
        "usdrecord's framing changed, or this fixture no longer moves the "
        "bounds -- check before trusting any unanchored comparison.")


def test_a_shared_camera_authors_one_identical_transform(tmp_path):
    """The property: same matrix on every stage, to the last digit."""
    a, b = tmp_path / "a.usda", tmp_path / "b.usda"
    shared = _block(n_side=8)
    write_cells(str(a), shared)
    write_cells(str(b), shared + _block(n_side=3, origin=(500.0, 0.0, 0.0)))

    info = rl.shared_camera([a, b])
    transforms = {tuple(p["transform"]) for p in info["per_stage"]}
    assert len(transforms) == 1, (
        f"shared_camera authored {len(transforms)} distinct transforms; the "
        "renders would not be comparable")
    assert info["n_stages"] == 2


def test_a_shared_camera_makes_the_frames_the_same_size(tmp_path):
    """``--imageWidth`` sets the width only; the camera sets the height.

    Auto-framing gave 400x291 for the same ``--imageWidth 400`` that an
    explicit square-aperture camera gave 400x400, so a pair taken without
    one can come back at two resolutions and be uncomparable before a
    single pixel is examined.
    """
    a, b = tmp_path / "a.usda", tmp_path / "b.usda"
    shared = _block(n_side=8)
    write_cells(str(a), shared)
    write_cells(str(b), shared + _block(n_side=3, origin=(500.0, 0.0, 0.0)))

    report = rl.render_comparison([a, b], tmp_path / "out",
                                  names=["a", "b"], width=360)
    sizes = {(f["width"], f["height"]) for f in report["frames"]}
    assert len(sizes) == 1, f"frames came back at {sorted(sizes)}"
    assert report["size"] == (360, 360)


def test_stages_with_different_up_axes_cannot_share_a_camera(tmp_path):
    """One camera cannot frame two worlds that disagree on which way is up."""
    y_up, z_up = tmp_path / "y.usda", tmp_path / "z.usda"
    write_cells(str(y_up), _block(n_side=5), up_axis="Y")
    write_cells(str(z_up), _block(n_side=5), up_axis="Z")
    with pytest.raises(rl.RenderError, match="up axes"):
        rl.shared_camera([y_up, z_up])


def test_the_camera_follows_the_stages_declared_up_axis(tmp_path):
    """Not a hardcoded axis.

    The one pre-existing camera helper hardcodes ``up=(0, 0, 1)`` while
    Bio-USD stages declare Y-up, which both tips the scene and walks the
    eye towards the degenerate case. This camera reads the stage.
    """
    y_up, z_up = tmp_path / "y.usda", tmp_path / "z.usda"
    write_cells(str(y_up), _block(n_side=5), up_axis="Y")
    write_cells(str(z_up), _block(n_side=5), up_axis="Z")

    assert rl.author_camera(y_up, save=False)["up"] == (0.0, 1.0, 0.0)
    assert rl.author_camera(z_up, save=False)["up"] == (0.0, 0.0, 1.0)


# ── B: vessels have to be rendered alone to be seen ──────────────────

def test_a_combined_render_cannot_see_its_own_vessels(tmp_path):
    """Why the vessel test below renders them alone.

    A coverage assertion on a cells+vessels stage would pass with the
    vasculature entirely absent: the cells dominate the frame and the
    capillaries move the drawn fraction by almost nothing. This pins that
    blindness so nobody later "simplifies" the vessel test into the
    combined stage and ends up with a guard that cannot fail.
    """
    cells = _block()
    vessels = _capillaries(axis="x")
    only, both = tmp_path / "only.usda", tmp_path / "both.usda"
    write_cells(str(only), cells)
    write_cells(str(both), cells, vessels=vessels)

    info = rl.shared_camera([only, both])
    a = rl.render(only, tmp_path / "only.png", camera=info["path"],
                  width=400, complexity="low")
    b = rl.render(both, tmp_path / "both.png", camera=info["path"],
                  width=400, complexity="low")

    delta = abs(a["drawn_fraction"] - b["drawn_fraction"])
    assert delta < 0.01, (
        f"the vessels changed the drawn fraction by {delta:.5f}, which is "
        "more than measured (~0). If vessels have become visible in a "
        "combined render, a combined coverage assertion may now be "
        "meaningful -- re-derive this before relying on it.")


def test_vessels_render_when_rendered_alone(tmp_path):
    """Rendered alone and broadside, the capillaries are unmistakable."""
    path = tmp_path / "vessels.usda"
    write_vessels(str(path), _capillaries(axis="x"))
    rl.author_camera(path)
    report = rl.render(path, tmp_path / "vessels.png", width=400)
    assert report["drawn_fraction"] > 0.01, (
        f"20 capillaries drew only {report['drawn_fraction']:.4%} of the "
        "frame")


# ── The report itself ────────────────────────────────────────────────

def test_coverage_reads_alpha_not_luminance(tmp_path):
    """The background is transparent, not white.

    A "is it blank?" check written against luminance would read the
    transparent background as black and pass a blank frame as "dark".
    """
    path = tmp_path / "cells.usda"
    write_cells(str(path), _block(n_side=6, color=(0.02, 0.02, 0.02)))
    rl.author_camera(path)
    report = rl.render(path, tmp_path / "dark.png", width=300)

    assert report["drawn_px"] > 0, (
        "near-black cells were read as background, so coverage is not using "
        "the alpha channel")
    assert report["mean_drawn_luminance"] < 120.0


def test_the_bounds_of_a_union_contain_every_stage(tmp_path):
    a, b = tmp_path / "a.usda", tmp_path / "b.usda"
    write_cells(str(a), _block(n_side=4))
    write_cells(str(b), _block(n_side=4, origin=(500.0, 0.0, 0.0)))

    lo_a, hi_a = rl.stage_bounds(a)
    lo_b, hi_b = rl.stage_bounds(b)
    lo_u, hi_u = rl.union_bounds([a, b])

    for i in range(3):
        assert lo_u[i] <= min(lo_a[i], lo_b[i]) + 1e-6
        assert hi_u[i] >= max(hi_a[i], hi_b[i]) - 1e-6
    assert hi_u[0] > hi_a[0], "the union did not grow to take in the far stage"
