"""The USD stage and the inspector carry the quantities that decide fate.

Three gaps, all of the same shape: the engine computed a quantity, the
viewer had no channel for it, and the viewer looked complete.

* MHC-I decides whether an NK cell kills and whether a T cell can see a
  target at all. The stage authored no such primvar.
* Tissue DHT, and whether a cell's fate depends on it, is what
  castration and enzalutamide act on -- the subject of the product. The
  stage authored neither.
* Immune cells appeared in no Plotly view on the 3D page: the inspector
  built its cell list from ``snap.cell_*`` only, and counted immune
  cells separately as ``n_immune``, so a page showing "T cells, NK
  cells, macrophages" in its own banner drew none of them.

The oxygen ramp is here too: ``interaction_usd`` hard-coded 0.05 as the
hypoxic threshold and asserted in a comment that it matched the engine,
which held 0.021 -- a factor of 2.381 -- and used 0.21 as the top of the
ramp, which is the ARTERIAL anchor, so a perfectly healthy cell at the
capillary level rendered at 49% brightness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cognisom.dashboard.engine_runner import CellSnapshot, EngineRunner
from cognisom.modules.oxygen_scale import (
    CAPILLARY_O2_LEVEL, HYPOXIC_O2_LEVEL,
)
from cognisom.visualization import interaction_usd
from cognisom.visualization import run_usd


# ── The colour ramps derive from the scale, not from a literal ───────

def test_the_hypoxia_threshold_is_the_engines_own():
    """A number that must equal another number is an import."""
    assert interaction_usd.HYPOXIA_THRESHOLD == HYPOXIC_O2_LEVEL


def test_the_top_of_the_ramp_is_the_capillary_not_the_artery():
    """0.21 is the SCALE ANCHOR -- what arterial means on this axis.

    A capillary is not an artery, and no cell in a run ever reaches the
    anchor, so a ramp topping out there renders every healthy cell dim.
    """
    assert interaction_usd.PERFUSED_O2 == CAPILLARY_O2_LEVEL
    assert interaction_usd.PERFUSED_O2 < 0.21


def _brightness(oxygen: float) -> float:
    """What `shade_by_oxygen` does to a white cell at this level.

    It scales a cell's own colour rather than returning a number, so the
    factor is read off white: (1, 1, 1) in, brightness out.
    """
    white = np.ones((1, 1, 3), dtype="float32")
    out = run_usd.shade_by_oxygen(
        white, np.array([[oxygen]], dtype="float32")
    )
    return float(out.reshape(3)[0])


def test_a_well_perfused_cell_renders_at_full_brightness():
    """MEASURED: it was 0.49 before this, for a cell holding exactly the
    level a capillary supplies -- because the ramp topped out at the
    arterial anchor, which no cell in a run ever reaches."""
    assert _brightness(CAPILLARY_O2_LEVEL) == pytest.approx(1.0, abs=1e-6)


def test_a_hypoxic_cell_renders_at_the_floor():
    assert _brightness(HYPOXIC_O2_LEVEL) < 0.4
    assert _brightness(0.0) < 0.4


def test_brightness_rises_with_oxygen_between_the_two_levels():
    """The ramp must discriminate where the biology does, not be flat
    across the band and then jump."""
    mid = (HYPOXIC_O2_LEVEL + CAPILLARY_O2_LEVEL) / 2
    assert _brightness(HYPOXIC_O2_LEVEL) < _brightness(mid) \
        < _brightness(CAPILLARY_O2_LEVEL)


def test_the_ramp_crosses_colour_at_the_engines_threshold():
    """Below the threshold the cell reads warm (starved), above it cool.

    Pinned as the PROPERTY; the exact hexes are a style choice.
    """
    below = interaction_usd.oxygen_color(HYPOXIC_O2_LEVEL * 0.5)
    above = interaction_usd.oxygen_color(CAPILLARY_O2_LEVEL)
    assert below[0] > below[2], "a starved cell should not read cool"
    assert above[2] > above[0], "a perfused cell should not read warm"


def test_the_run_writers_ramp_uses_the_same_two_levels():
    assert run_usd.OXYGEN_FULL == CAPILLARY_O2_LEVEL
    assert run_usd.OXYGEN_HYPOXIC == HYPOXIC_O2_LEVEL


# ── The stage authors the channels that decide fate ──────────────────

#: primvar -> what it carries. Each is a quantity a module computes per
#: cell and the stage had no way to show.
REQUIRED_PRIMVARS = {
    "bio:cell:mhc1": "whether a killer can see this cell",
    "cognisom:cell:dhtNanomolar": "the androgen signal at this cell",
    "cognisom:cell:androgenDependent": "whether that signal decides its fate",
    "cognisom:cell:oxygen": "the level the hypoxia gate reads",
}


@pytest.mark.parametrize("primvar", sorted(REQUIRED_PRIMVARS))
def test_the_writer_authors_the_primvar(primvar: str):
    source = (
        REPO_ROOT / "cognisom" / "visualization" / "run_usd.py"
    ).read_text()
    assert primvar in source, (
        f"the stage carries no {primvar} ({REQUIRED_PRIMVARS[primvar]})"
    )


def test_the_snapshot_records_what_the_stage_needs():
    """A primvar authored from a field the snapshot never captured would
    write a default for every cell on every frame -- which is how MHC-I
    came to have a default of 1.0, the most flattering reading there
    is."""
    fields = set(CellSnapshot.__dataclass_fields__)
    for name in ("cell_mhc1", "cell_dht_nM", "cell_ar_dependent",
                 "cell_oxygen"):
        assert name in fields, f"CellSnapshot does not record {name}"


# ── The inspector shows the immune cells ─────────────────────────────

def _runner_with_immune():
    runner = EngineRunner.__new__(EngineRunner)
    runner.cell_snapshots = [
        CellSnapshot(
            time=1.0,
            cell_positions=np.array([[0.0, 0.0, 0.0], [11.0, 0.0, 0.0]]),
            cell_types=["normal", "cancer"],
            cell_phases=["G1", "S"],
            cell_oxygen=[0.08, 0.02],
            cell_mhc1=[1.0, 0.3],
            cell_ids=[1, 2],
            cell_glucose=[5.0, 4.0],
            cell_atp=[900.0, 600.0],
            cell_age=[1.0, 1.0],
            immune_positions=np.array([[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]]),
            immune_types=["T_cell", "macrophage"],
            immune_ids=[101, 102],
            immune_activated=[True, False],
            immune_polarization=[0.0, -0.8],
        )
    ]
    return runner


def test_the_inspector_frame_contains_the_immune_cells():
    """They were counted and not placed: n_immune said three, and the
    cell list the 3D viewers read held none of them."""
    frame, = _runner_with_immune().get_inspection_history()
    compartments = {c["compartment"] for c in frame["cells"]}
    assert compartments == {"tissue", "immune"}
    assert len([c for c in frame["cells"] if c["compartment"] == "immune"]) == 2


def test_an_immune_cell_carries_its_identity_not_its_row():
    frame, = _runner_with_immune().get_inspection_history()
    immune = [c for c in frame["cells"] if c["compartment"] == "immune"]
    assert {c["cell_id"] for c in immune} == {101, 102}
    assert {c["cell_type"] for c in immune} == {"T_cell", "macrophage"}
    assert [c["activated"] for c in immune] == [True, False]


def test_an_unmodelled_quantity_on_an_immune_cell_is_nan():
    """Not zero, and not a flattering default.

    ImmuneCell has no metabolism: no oxygen, glucose, ATP, age or
    MHC-I. Reporting 0.0 would put every immune cell at the bottom of
    the oxygen ramp and in the middle of a hypoxic field that is not
    there; reporting 1.0 for MHC-I is what the stage used to do, and it
    is the most flattering reading available.
    """
    frame, = _runner_with_immune().get_inspection_history()
    immune = [c for c in frame["cells"] if c["compartment"] == "immune"]
    for cell in immune:
        for key in ("oxygen", "glucose", "atp", "age", "mhc1_expression"):
            assert np.isnan(cell[key]), (
                f"an immune cell reports {key} = {cell[key]!r}, which the "
                f"engine does not model for it"
            )
        assert cell["phase"] == "not modelled"


def test_the_tissue_means_exclude_the_immune_cells():
    """Averaging NaN oxygen over the infiltrate would make every mean on
    the page NaN; averaging a substituted zero would drag it down. The
    means are taken over the tissue, before the immune cells are
    added."""
    frame, = _runner_with_immune().get_inspection_history()
    assert frame["n_alive"] == 2
    assert frame["n_cancer"] == 1
    assert frame["n_normal"] == 1
    assert frame["mean_oxygen"] == pytest.approx((0.08 + 0.02) / 2)
    assert not np.isnan(frame["mean_oxygen"])
    assert frame["mean_glucose"] == pytest.approx((5.0 + 4.0) / 2)
    assert frame["n_immune"] == 2


def test_a_run_with_no_immune_cells_is_unchanged():
    """The commonest case must not have gained an empty compartment."""
    runner = EngineRunner.__new__(EngineRunner)
    runner.cell_snapshots = [
        CellSnapshot(
            time=1.0,
            cell_positions=np.array([[0.0, 0.0, 0.0]]),
            cell_types=["normal"], cell_phases=["G1"],
            cell_oxygen=[0.08], cell_mhc1=[1.0], cell_ids=[1],
            cell_glucose=[5.0], cell_atp=[900.0], cell_age=[1.0],
        )
    ]
    frame, = runner.get_inspection_history()
    assert len(frame["cells"]) == 1
    assert frame["cells"][0]["compartment"] == "tissue"


# ── A snapshot is duck-typed, not required to be CellSnapshot ────────

def test_a_snapshot_without_the_new_fields_still_writes():
    """Adding a channel must not break every older run.

    `write_run` reads its snapshots by attribute, and callers pass their
    own objects: saved runs from before a field existed, and the test
    fixtures across this suite that build a minimal stand-in. A bare
    `s.cell_dht_nM` made the exporter raise AttributeError on all of
    them -- it took down 17 RTX streamer tests at once, for a field none
    of them had asked for.
    """
    import tempfile

    class _Minimal:
        """Exactly the fields the writer needed before 2026-12-15."""
        time = 0.0
        cell_ids = [1, 2]
        cell_positions = np.array([[0.0, 0.0, 0.0], [11.0, 0.0, 0.0]])
        cell_types = ["normal", "cancer"]
        cell_phases = ["G1", "S"]
        cell_oxygen = [0.08, 0.02]
        cell_age = [1.0, 1.0]
        immune_ids = []
        immune_positions = np.zeros((0, 3))
        immune_types = []
        immune_activated = []
        capillary_starts = []
        capillary_ends = []
        lymph_starts = []
        lymph_ends = []

    for name in ("cell_mhc1", "cell_dht_nM", "cell_ar_dependent"):
        assert not hasattr(_Minimal, name), (
            f"the fixture must NOT carry {name} -- that is the whole point"
        )

    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "run.usda")
        report = run_usd.write_run(
            out, None, snapshots=[_Minimal()], events=[], fps=24.0)

    assert report.cells == 2, (
        "the writer dropped the cells it was handed"
    )


def test_a_snapshot_with_the_new_fields_authors_them():
    """The other half: present means authored, absent means absent.

    A getattr default that quietly swallowed a field that WAS there
    would pass the test above and author nothing.
    """
    import tempfile

    class _Full:
        time = 0.0
        cell_ids = [1, 2]
        cell_positions = np.array([[0.0, 0.0, 0.0], [11.0, 0.0, 0.0]])
        cell_types = ["normal", "cancer"]
        cell_phases = ["G1", "S"]
        cell_oxygen = [0.08, 0.02]
        cell_age = [1.0, 1.0]
        cell_mhc1 = [1.0, 0.3]
        cell_dht_nM = [0.34, 0.12]
        cell_ar_dependent = [False, True]
        immune_ids = []
        immune_positions = np.zeros((0, 3))
        immune_types = []
        immune_activated = []
        capillary_starts = []
        capillary_ends = []
        lymph_starts = []
        lymph_ends = []

    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "run.usda")
        run_usd.write_run(
            out, None, snapshots=[_Full()], events=[], fps=24.0)
        text = Path(out).read_text()

    for primvar in ("bio:cell:mhc1", "cognisom:cell:dhtNanomolar",
                    "cognisom:cell:androgenDependent"):
        assert primvar in text, (
            f"{primvar} was recorded on the snapshot and not authored"
        )
