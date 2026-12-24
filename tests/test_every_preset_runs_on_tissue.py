"""Every preset runs on tissue, not on a bead necklace.

Until now every preset but TissueSlab seeded a RING: about 90 cells on a
circle 1 um thick with a 100 um hole in the middle. It looked like a
necklace in the renderer, and it was wrong in a way that decided the
biology: immune cells were 12.6-36.7% of ALL cells in those presets,
against about 3% in real stroma, so a crowd of killers met a handful of
tumour cells in a patch the width of a hair and every run ended with the
tumour cleared -- including the one labelled "fast-dividing tumor with
reduced immune response".

Each preset is re-expressed on a tissue volume by one rule anchored on
Baseline, so each keeps its character RELATIVE to Baseline rather than
its toy-sized absolute counts. tissue="ring" keeps the legacy layout for
the tests that pin what was calibrated on it; they say so explicitly.

The default was the close-packed slab until 2026-11-07 and is now the
measured prostate SECTION: same population, but occupancy taken from a
real section, so each cell has ~5.0 neighbours instead of the slab's
~7.8. Every test here that is about a layout names it.

Measured on the 2 h slab runs (seed 1):

    preset            cancer   T/NK/Mac   immune share   cancer after 2 h
    Baseline              80   28/18/14        2.9%           80 -> 34
    Aggressive Tumor     240    14/9/7         1.4%          240 -> 224
    Immunotherapy        120   69/35/23        5.9%          120 -> 40

The aggressive tumour now persists. (Re-measured 2026-11-07, after the
90 h normal division time, kill calibration and immune patrolling: it
no longer even shrinks in 2 h -- 240 -> 253/248/248 on the slab, seeds
1-3, and 240 -> 247/251/246 on the section.) Baseline is still cleared fast: the
innate arm kills on 80% of contacts with no source for that number,
which is item 2 of the realism plan, not this one. (Since done: the
infiltrate is now split as prostate tumours are and every per-contact
number is calibrated -- tests/test_kill_calibration.py. The counts in
the table above are the ones this file was written against.)
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import pytest

from cognisom.dashboard.engine_runner import (
    SCENARIOS, TISSUE_LAYOUTS, EngineRunner, slab_variant,
)

RING_PRESETS = [name for name, cfg in SCENARIOS.items()
                if cfg.get("cellular", {}).get("seeding") != "slab"]
IMMUNE = ("n_t_cells", "n_nk_cells", "n_macrophages")


def _immune_total(cfg):
    return sum(cfg.get("immune", {}).get(k, 0) for k in IMMUNE)


def _immune_share(cfg):
    cell = cfg["cellular"]
    return _immune_total(cfg) / (
        cell["n_normal_cells"] + cell["n_cancer_cells"] + _immune_total(cfg))


# ── the default ───────────────────────────────────────────────────


def test_the_default_tissue_is_the_section():
    """The measured layout, not the one that over-connects every cell."""
    runner = EngineRunner()
    assert runner.tissue == "section"
    assert runner.module_configs["cellular"]["seeding"] == "section"
    assert runner.module_configs["immune"]["seeding"] == "section"
    assert runner.module_configs["vascular"]["layout"] == "section"


def test_the_slab_is_still_there_when_asked_for():
    runner = EngineRunner(tissue="slab")
    assert runner.tissue == "slab"
    assert runner.module_configs["cellular"]["seeding"] == "slab"
    assert runner.module_configs["immune"]["seeding"] == "slab"
    assert runner.module_configs["vascular"]["layout"] == "slab"


def test_the_ring_is_still_there_when_asked_for():
    runner = EngineRunner(tissue="ring")
    assert runner.tissue == "ring"
    assert runner.module_configs["cellular"].get("seeding", "ring") == "ring"
    assert runner.module_configs["cellular"]["n_normal_cells"] == 80


def test_an_unknown_tissue_is_refused():
    """The inventory is pinned so a new layout has to be declared here.

    'section' was added for the measured-density layout
    (cognisom/modules/tissue_section.py, tests in
    test_tissue_section_layout.py). Adding a layout without updating
    this list is the thing the assertion exists to catch; the layouts
    themselves are specified in their own files, not here.
    """
    with pytest.raises(ValueError, match="tissue must be one of"):
        EngineRunner(tissue="sheet")
    assert TISSUE_LAYOUTS == ("slab", "ring", "section")


def test_a_parameter_passed_where_a_module_belongs_is_refused():
    """``overrides`` is keyed by MODULE, and used to drop a bad key.

    The silent drop is worse than it sounds, because what it silences is
    the experiment rather than the run. Measuring the cell-loss term on
    2026-12-23 with
    ``overrides={'cancer_cell_loss_factor': 0.0}`` -- the parameter
    hoisted out of its module dict -- changed nothing, so the arm WITH
    the term and the arm WITHOUT it came back identical, which reads
    exactly like a parameter that does not matter. The treatment path
    eleven lines up already collects what it could not apply and says
    so ("said, not swallowed"); this one did not.

    It refuses rather than warns because, unlike that path, there is no
    innocent case: ``module_configs`` is a fixed dict carrying every
    module name whatever the scenario, so a key it lacks is never a
    preset that lacks the module.
    """
    with pytest.raises(ValueError, match="overrides is keyed by MODULE"):
        EngineRunner(overrides={"cancer_cell_loss_factor": 0.0})
    # The message has to name the fix, not just the fault.
    with pytest.raises(ValueError, match=r"'cellular'"):
        EngineRunner(overrides={"division_time_cancer": 12.0})
    # A real module key still goes through untouched.
    runner = EngineRunner(
        overrides={"cellular": {"cancer_cell_loss_factor": 0.0}})
    assert runner.module_configs["cellular"][
        "cancer_cell_loss_factor"] == 0.0


def test_tissueslab_passes_through_untouched():
    assert slab_variant(SCENARIOS["TissueSlab"]) == SCENARIOS["TissueSlab"]


def test_the_conversion_does_not_edit_the_presets_in_place():
    before = repr(SCENARIOS["Aggressive Tumor"])
    slab_variant(SCENARIOS["Aggressive Tumor"])
    assert repr(SCENARIOS["Aggressive Tumor"]) == before


# ── the artefact the ring carried ─────────────────────────────────


@pytest.mark.parametrize("name", RING_PRESETS)
def test_immune_cells_are_a_tissue_fraction_not_a_crowd(name):
    """In the ring presets immune cells were 12.6-36.7% of all cells.
    In stroma they are a few percent."""
    ring = SCENARIOS[name]
    ring_share = _immune_total(ring) / (
        ring["cellular"]["n_normal_cells"] + ring["cellular"]["n_cancer_cells"]
        + _immune_total(ring))
    slab_share = _immune_share(slab_variant(ring))
    assert ring_share > 0.12, "the ring presets really were this dense"
    assert 0.01 <= slab_share <= 0.07, f"{name}: {slab_share:.1%}"


@pytest.mark.parametrize("name", RING_PRESETS)
def test_every_preset_fills_the_same_tissue_volume(name):
    cell = slab_variant(SCENARIOS[name])["cellular"]
    assert cell["n_normal_cells"] + cell["n_cancer_cells"] == 2040


# ── each preset keeps its character ───────────────────────────────


def test_baseline_maps_onto_the_slab_spec():
    """The anchor: Baseline's 10 ring cancer cells become the slab
    spec's 80, and its 26-cell infiltrate becomes TissueSlab's 60."""
    base = slab_variant(SCENARIOS["Baseline"])
    assert base["cellular"]["n_cancer_cells"] == 80
    assert _immune_total(base) == _immune_total(SCENARIOS["TissueSlab"]) == 60


def test_the_aggressive_tumour_is_bigger_and_less_watched():
    base = slab_variant(SCENARIOS["Baseline"])
    aggr = slab_variant(SCENARIOS["Aggressive Tumor"])
    assert aggr["cellular"]["n_cancer_cells"] > base["cellular"]["n_cancer_cells"]
    assert _immune_total(aggr) < _immune_total(base)
    assert aggr["cellular"]["division_time_cancer"] == 8.0, "passes through"


def test_immunotherapy_keeps_its_infiltrate_and_its_drug():
    base = slab_variant(SCENARIOS["Baseline"])
    immuno = slab_variant(SCENARIOS["Immunotherapy"])
    # The T cells are what anti-PD-1 expands: 2.5x Baseline's, as on the ring.
    assert immuno["immune"]["n_t_cells"] > 2 * base["immune"]["n_t_cells"]
    assert _immune_total(immuno) > 1.5 * _immune_total(base)
    assert immuno["immune"]["checkpoint_block"] == 1.0


@pytest.mark.parametrize("name", RING_PRESETS)
def test_each_lineage_keeps_its_ratio_to_baseline(name):
    # Each preset used to keep its own ring mix, which was ~31% NK in every
    # one of them; prostate tumours carry ~10%. Baseline is now split as
    # TCGA PRAD is (tests/test_kill_calibration.py) and every other preset
    # keeps, lineage by lineage, its ratio to Baseline.
    base_ring = SCENARIOS["Baseline"]["immune"]
    base_slab = slab_variant(SCENARIOS["Baseline"])["immune"]
    ring, slab = SCENARIOS[name]["immune"], slab_variant(SCENARIOS[name])["immune"]
    for key in IMMUNE:
        expected = base_slab[key] * ring[key] / base_ring[key]
        assert slab[key] == max(1, round(expected)), key


def test_hypoxia_gets_sparser_vessels_agreed_by_all_three_modules():
    """The slab ignores n_capillaries, so the ring's 3-of-8 capillaries
    becomes a wider lattice pitch. The three modules that read the slab
    spec must agree on it, or the tissue and its vessels disagree about
    where the tissue is."""
    hyp = slab_variant(SCENARIOS["Hypoxia"])
    pitches = {hyp[m]["slab"]["vessel_pitch"] for m in ("cellular", "vascular", "immune")}
    assert pitches == {35.9}, pitches
    assert hyp["vascular"]["exchange_rate"] == 0.4, "passes through"
    assert "slab" not in slab_variant(SCENARIOS["Baseline"])["vascular"]


def test_metastasis_keeps_its_lymphatics_on_the_tumour_margin():
    """The ring preset drew its lymphatic ring through the margin of a
    ~17 um tumour at (120, 120, 50). On the slab the nodule is elsewhere
    and bigger, so the ring follows it and keeps its proportions."""
    from cognisom.modules.tissue_slab import seed_slab, slab_spec, rng_from

    meta = slab_variant(SCENARIOS["Metastasis Risk"])
    lym = meta["lymphatic"]
    spec = slab_spec(**meta["cellular"].get("slab", {}))
    layout = seed_slab(meta["cellular"]["n_normal_cells"],
                       meta["cellular"]["n_cancer_cells"],
                       spacing=spec["spacing"], layers=spec["layers"],
                       center=spec["center"], nodule_offset=spec["nodule_offset"],
                       jitter=spec["jitter"], rng=rng_from(spec["seed"]))
    assert lym["ring_centre_um"] == pytest.approx(tuple(layout["nodule_center"]))
    assert lym["ring_inner_um"] < layout["nodule_radius"] < lym["ring_outer_um"]
    assert lym["metastasis_probability"] == 0.01, "passes through"


def test_androgen_deprivation_keeps_its_castrate_serum():
    adt = slab_variant(SCENARIOS["Androgen Deprivation"])
    assert adt["vascular"]["serum_total_testosterone_nM"] == pytest.approx(17.0 * 0.06)


# ── it is tissue ──────────────────────────────────────────────────


@pytest.mark.parametrize("tissue", ["slab", "section"])
def test_the_seeded_cells_touch_their_neighbours(tissue):
    """The ring's normal cells sat on one circle with a 100 um hole. On
    both tissue layouts cells are in contact: median nearest neighbour
    9.19 um on the slab, 9.51 um on the section (measured 2026-11-07).
    The section leaves lumens empty, so it has FEWER neighbours per cell,
    not more distant ones; z extent 65.9 um slab, 56.9 um section."""
    from cognisom.modules.tissue_slab import nearest_neighbour_distances

    runner = EngineRunner(scenario="Baseline", tissue=tissue)
    with redirect_stdout(io.StringIO()):
        runner.build()
    cells = runner.engine.modules["cellular"].cells
    pts = np.array([c.position for c in cells.values()], dtype=float)
    median = float(np.median(nearest_neighbour_distances(pts)))
    assert 7.0 < median <= 12.0, median
    extent = pts.max(axis=0) - pts.min(axis=0)
    assert extent[2] > 40.0, "a volume, not a sheet one cell thick"


@pytest.mark.slow
@pytest.mark.timeout(400)
@pytest.mark.parametrize("tissue", ["slab", "section"])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_every_preset_runs_on_both_tissues(name, tissue):
    np.random.seed(1)
    runner = EngineRunner(dt=0.05, duration=0.5, scenario=name,
                          tissue=tissue, snapshot_interval_hours=0.25)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    assert len(runner.cell_snapshots[-1].cell_ids) > 1000


@pytest.mark.slow
@pytest.mark.timeout(400)
@pytest.mark.parametrize("tissue", ["slab", "section"])
def test_the_aggressive_tumour_is_no_longer_wiped_out(tissue):
    """On the ring, 13 immune cells cleared all 30 cancer cells within 12 h.
    On tissue, with a tissue-fraction infiltrate, most of the tumour is
    still there after 2 h. Measured 2026-11-07, seed 1: 240 -> 253 on the
    slab, 240 -> 247 on the section (the 240 -> 224 this once recorded
    predates the 90 h normal division time and immune patrolling)."""
    np.random.seed(1)
    runner = EngineRunner(dt=0.05, duration=2.0, scenario="Aggressive Tumor",
                          tissue=tissue, snapshot_interval_hours=0.5)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    start = runner.cell_snapshots[0].cell_types.count("cancer")
    end = runner.cell_snapshots[-1].cell_types.count("cancer")
    assert start == 240
    assert end > 0.5 * start, f"{start} -> {end}"
