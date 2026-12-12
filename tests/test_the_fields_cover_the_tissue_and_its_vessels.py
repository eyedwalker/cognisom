"""A diffusion field has to cover the tissue AND the vessels feeding it.

``section_variant`` sizes the spatial grid from the realised layout,
because a section's depth is derived -- density is measured and only
depth is free -- so the grid cannot be a constant. It did that from the
PRESET's geometry only. Geometry arriving as an ``overrides`` entry on
:class:`EngineRunner` is applied AFTER the variant is built, so a caller
who widened the window or asked for more cells got tissue the fields did
not cover, and nothing said so.

MEASURED 2026-12-08, asking for a 600 um window:

    window   grid        domain um        voxels
       240   (26,26,7)   260 x 260 x 70    4,732
       400   (42,42,4)   420 x 420 x 40    7,056
       600   (62,62,3)   620 x 620 x 30   11,532

Without the override reaching ``section_variant`` the 600 um window kept
the 240 um window's (26, 26, 7) grid: the fields covered the first
260 um of a 620 um block and every cell beyond was outside the grid.

THE OTHER HALF IS THE VESSELS. ``_assemble_matrix`` skips an
out-of-domain Dirichlet index, so a capillary outside the grid is
accepted, contributes nothing, and is still counted as a capillary
everywhere else -- by the vascular module, by the Methods page, by the
renderer. Lose them all and the oxygen field relaxes to zero and every
cell reads anoxic, which looks like a dramatic hypoxia result.

MEASURED, the way that happens: ``capillary_lattice`` displaces each
vessel by ``vessel_jitter * vessel_pitch`` and each END by
``vessel_tilt * vessel_pitch``. Both are FRACTIONS OF THE PITCH, so the
shipped 22 um pitch displaces by at most 4 um -- inside the box's own
8.5 um inset -- while a 600 um pitch displaces by up to 108 um. A 620 um
block at a 600 um pitch put both of its capillaries OUTSIDE the box
(x = -24.6 and 629.2) and the run came back 100% anoxic with a median of
0.00 mmHg. Zeroing jitter and tilt puts them at x = 8.5 and 611.5,
indices 0 and 61 of a 62-wide grid: inside, and 603 um apart (611.5 - 8.5).

What is pinned here is the PROPERTY -- the fields cover the cells, a
vessel that feeds nothing is refused, the shipped presets do not trip
that refusal -- not the table above, which is evidence sitting beside
the claim.
"""

from __future__ import annotations

import numpy as np
import pytest

from cognisom.dashboard.engine_runner import (
    EngineRunner, SCENARIOS, section_variant,
)
from cognisom.modules.spatial_module import SpatialModule
from cognisom.modules.tissue_section import (
    rng_from, section_bounds, section_spec, seed_section,
)
from cognisom.modules.tissue_slab import capillary_lattice

SEED = 7
CANCER_SHARE = 80.0 / 2040.0


def _population(n_total: int) -> dict:
    n_cancer = max(1, int(round(n_total * CANCER_SHARE)))
    return {"n_normal_cells": n_total - n_cancer, "n_cancer_cells": n_cancer}


def _grid_of(cfg) -> tuple:
    spatial = cfg["spatial"]
    return tuple(spatial["grid_size"]), float(spatial["resolution"])


# ── the grid follows the geometry it is given ────────────────────────

@pytest.mark.parametrize("window, expect_xy", [(240.0, 26), (400.0, 42),
                                               (600.0, 62)])
def test_a_window_override_resizes_the_spatial_grid(window, expect_xy):
    """A wider window gets a wider grid, not the preset's."""
    cfg = section_variant(SCENARIOS["Baseline"], section={"window": window})
    (nx, ny, _nz), res = _grid_of(cfg)
    assert nx == ny == expect_xy, (
        f"a {window:.0f} um window needs a {expect_xy}-voxel grid in plane "
        f"at {res:g} um, got {nx} x {ny}. If this is 26 the override is not "
        f"reaching section_variant and the fields cover only the first "
        f"{26 * res:.0f} um.")
    assert nx * res >= window, (
        f"the grid spans {nx * res:.0f} um, short of the {window:.0f} um "
        f"window it is supposed to cover")


def test_a_population_override_resizes_the_spatial_grid():
    """More cells is more tissue, so it is more grid -- in DEPTH.

    Density is measured and only depth is free, so a population override
    deepens the section. A grid still cut for the preset's population
    would stop above the extra layers.
    """
    small = section_variant(SCENARIOS["Baseline"],
                            section={"window": 600.0},
                            population=_population(2040))
    large = section_variant(SCENARIOS["Baseline"],
                            section={"window": 600.0},
                            population=_population(12700))
    (sx, sy, sz), _res = _grid_of(small)
    (lx, ly, lz), _res = _grid_of(large)
    assert (lx, ly) == (sx, sy), (
        "the window did not change, so the in-plane grid should not either")
    assert lz > sz, (
        f"asking for 6x the cells at the same window must deepen the "
        f"section, but z stayed {sz} -> {lz}. A population override that "
        f"does not reach section_variant leaves the extra layers outside "
        f"the fields.")


def test_every_seeded_cell_is_inside_the_grid_at_a_large_window():
    """The invariant, stated directly: the fields cover the cells.

    This is the property the two tests above are a proxy for, checked
    against the cells that are actually placed rather than against an
    expected grid shape.
    """
    window, n_total = 600.0, 12700
    pop = _population(n_total)
    cfg = section_variant(SCENARIOS["Baseline"],
                          section={"window": window}, population=pop)
    (nx, ny, nz), res = _grid_of(cfg)

    spec = section_spec(window=window)
    layout = seed_section(
        pop["n_normal_cells"], pop["n_cancer_cells"],
        section=spec["section"], window=spec["window"],
        bin_um=spec["bin_um"], spacing=spec["spacing"],
        jitter=spec["jitter"], center=spec["center"],
        nodule_offset=spec["nodule_offset"], rng=rng_from(spec["seed"]))

    positions = np.vstack([np.asarray(layout["normal"], dtype=float),
                           np.asarray(layout["cancer"], dtype=float)])
    assert len(positions) > 0
    idx = (positions / res).astype(int)
    inside = ((idx >= 0).all(axis=1)
              & (idx[:, 0] < nx) & (idx[:, 1] < ny) & (idx[:, 2] < nz))
    outside = int((~inside).sum())
    assert outside == 0, (
        f"{outside} of {len(positions)} seeded cells fall outside the "
        f"{(nx, ny, nz)} grid ({nx * res:.0f} x {ny * res:.0f} x "
        f"{nz * res:.0f} um). A cell outside the grid reads 0.0 from every "
        f"field, which for oxygen is indistinguishable from anoxia.")


def test_an_engine_runner_window_override_reaches_the_grid():
    """End to end: the override path a caller actually uses."""
    window = 600.0
    runner = EngineRunner(
        dt=0.05, duration=0.0, tissue="section",
        modules_enabled={"cellular": True, "vascular": True, "spatial": True},
        overrides={"cellular": {"section": {"window": window}}})
    nx, ny, _nz = runner.module_configs["spatial"]["grid_size"]
    res = float(runner.module_configs["spatial"]["resolution"])
    assert nx * res >= window, (
        f"EngineRunner was given a {window:.0f} um window but its spatial "
        f"grid spans only {nx * res:.0f} um")


# ── a vessel that feeds nothing is refused ───────────────────────────

class _FakeCapillary:
    """The slice of Capillary the Dirichlet loop touches."""

    def __init__(self, capillary_id, start, end, oxygen=0.21):
        self.capillary_id = capillary_id
        self.start = np.asarray(start, dtype=float)
        self.end = np.asarray(end, dtype=float)
        self.oxygen = float(oxygen)
        self.glucose = 5.0
        self.testosterone = 0.0

    def get_position(self, t):
        return self.start + float(t) * (self.end - self.start)


class _FakeVascular:
    def __init__(self, caps):
        self.capillaries = {c.capillary_id: c for c in caps}


def _module_with(caps, grid=(10, 10, 4)):
    mod = SpatialModule(config={"grid_size": grid, "resolution": 10.0})
    mod.initialize()
    mod.set_vascular_module(_FakeVascular(caps))
    return mod


def test_a_capillary_that_misses_the_grid_is_refused():
    """Not one sample in the grid means it perfuses nothing. Say so."""
    # grid spans 0..100 um in x; this vessel runs well outside it
    stray = _FakeCapillary(1, (-250.0, 50.0, 20.0), (-250.0, 50.0, 20.0))
    mod = _module_with([stray])
    with pytest.raises(RuntimeError) as excinfo:
        mod._sync_sources_sinks()
    message = str(excinfo.value)
    assert "capillary 1" in message, message
    assert "outside" in message.lower(), message
    # the message has to say WHY, because the cause is not local
    assert "jitter" in message.lower(), (
        "the refusal should name vessel_jitter scaling with vessel_pitch, "
        f"which is how this happens in practice: {message}")


def test_a_capillary_inside_the_grid_is_accepted():
    """The mirror of the test above: the guard is not firing on everything."""
    good = _FakeCapillary(1, (50.0, 5.0, 20.0), (50.0, 95.0, 20.0))
    mod = _module_with([good])
    mod._sync_sources_sinks()                      # must not raise
    oxygen = mod.fields["oxygen"]
    landed = [idx for idx, _v in oxygen.dirichlet
              if oxygen._is_valid_index(idx)]
    assert landed, "a vessel through the middle of the grid pinned no voxel"


def test_a_vessel_may_overhang_the_box_without_being_refused():
    """A single miss is normal: the lattice overhangs by design.

    ``capillary_lattice`` extends every vessel past the tissue at both
    ends so that ``distance_to`` measures a perpendicular rather than an
    endpoint. Those end samples fall outside the grid, and refusing on
    one miss would refuse every well-formed vessel.
    """
    overhung = _FakeCapillary(1, (50.0, -30.0, 20.0), (50.0, 130.0, 20.0))
    mod = _module_with([overhung])
    mod._sync_sources_sinks()                      # must not raise
    oxygen = mod.fields["oxygen"]
    idxs = [idx for idx, _v in oxygen.dirichlet]
    assert any(not oxygen._is_valid_index(i) for i in idxs), (
        "this fixture is meant to overhang the grid; if nothing missed, "
        "it is not testing what it claims to")
    assert any(oxygen._is_valid_index(i) for i in idxs)


def test_the_shipped_section_keeps_every_capillary_inside_the_grid():
    """The new refusal must not fire on what ships.

    Runs the real default geometry rather than a fixture, because the
    thing worth knowing is whether the shipped pitch and jitter land
    inside the shipped grid.
    """
    runner = EngineRunner(
        dt=0.05, duration=0.2, tissue="section",
        modules_enabled={"cellular": True, "vascular": True, "spatial": True})
    runner.run()                                   # must not raise
    oxygen = runner.engine.modules["spatial"].fields["oxygen"]
    pinned = [idx for idx, _v in oxygen.dirichlet]
    assert pinned, (
        "the oxygen field holds no Dirichlet voxel at all, so this test is "
        "not looking at what it claims to -- the run executed no step that "
        "synced the fields")
    assert all(oxygen._is_valid_index(idx) for idx in pinned), (
        f"{sum(not oxygen._is_valid_index(i) for i in pinned)} of "
        f"{len(pinned)} capillary samples in the SHIPPED section fall "
        f"outside its own oxygen grid")


# ── why it happens: the displacement is a fraction of the pitch ──────

@pytest.mark.parametrize("pitch", [22.0, 600.0])
def test_vessel_displacement_scales_with_the_pitch(pitch):
    """Documents the cause, so the next large pitch is not a surprise.

    jitter and tilt are fractions of the PITCH, so the displacement a
    sparse lattice applies is an order of magnitude larger than a dense
    one's -- and the tissue box's inset does not grow with it.
    """
    spec = section_spec(window=600.0, vessel_pitch=pitch)
    budget = (spec["vessel_jitter"] + spec["vessel_tilt"]) * pitch
    assert budget == pytest.approx(0.18 * pitch), (
        "this test is about jitter + tilt being fractions of the pitch; "
        "if that changed, the claim above needs rewriting, not this number")
    if pitch >= 600.0:
        assert budget > 100.0, (
            f"a {pitch:.0f} um pitch displaces a vessel by up to "
            f"{budget:.0f} um, which is how both margin vessels left a "
            f"620 um box")


def test_zeroing_jitter_puts_the_margin_vessels_inside_the_block():
    """The configuration a margin-vessel block actually needs."""
    window, n_total = 600.0, 12700
    pop = _population(n_total)
    spec = section_spec(window=window, vessel_pitch=600.0,
                        vessel_jitter=0.0, vessel_tilt=0.0)
    lo, hi = section_bounds(
        pop["n_normal_cells"], pop["n_cancer_cells"],
        section=spec["section"], window=spec["window"],
        bin_um=spec["bin_um"], spacing=spec["spacing"],
        jitter=spec["jitter"], center=spec["center"])
    segments = capillary_lattice(
        lo, hi, pitch=spec["vessel_pitch"], axis=spec["vessel_axis"],
        jitter=spec["vessel_jitter"], tilt=spec["vessel_tilt"],
        rng=rng_from(spec["seed"]))

    cfg = section_variant(SCENARIOS["Baseline"],
                          section={"window": window, "vessel_pitch": 600.0,
                                   "vessel_jitter": 0.0, "vessel_tilt": 0.0},
                          population=pop)
    (nx, _ny, _nz), res = _grid_of(cfg)

    xs = sorted(float(s[0]) for s, _e in segments)
    assert len(segments) == 2, (
        f"a pitch at the block's own width should give two margin vessels, "
        f"got {len(segments)}")
    for x in xs:
        assert 0.0 <= x < nx * res, (
            f"vessel at x={x:.1f} is outside the {nx * res:.0f} um grid")
        assert 0 <= int(x / res) < nx
    separation = xs[-1] - xs[0]
    assert separation > 500.0, (
        f"the two margin vessels are only {separation:.0f} um apart, so this "
        f"is not the sparse geometry the block exists to create")
