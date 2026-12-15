"""The field viewer and the interaction viewer can read a real run.

They could not. ``SpatialModule`` has held a real 3D ``np.ndarray`` per
field since it was written and the dashboard never asked for one; the
``InteractionRecorder`` has held every immune kill with both ends
identified and the network viewer never asked for those either. Both
viewers filled the gap from a seeded random number generator instead.

These tests pin the two accessors that close it, and the renderer
changes that let what they return actually be drawn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cognisom.dashboard.engine_runner import EngineRunner
from cognisom.visualization.interaction_recorder import VisualEvent
from cognisom.visualization.network_renderer import InteractionNetworkRenderer


# ── get_field_grids: a run, or nothing ───────────────────────────────

def test_no_engine_means_no_fields():
    """Not an empty grid of the right shape. Nothing."""
    runner = EngineRunner.__new__(EngineRunner)
    runner.engine = None
    assert runner.get_field_grids() == {}


class _FakeField:
    def __init__(self, array):
        self.concentration = np.asarray(array, dtype=np.float32)


class _FakeModule:
    def __init__(self, fields, resolution=10.0):
        self.fields = fields
        self.resolution = resolution


class _FakeEngine:
    def __init__(self, modules, time=2.5):
        self.modules = modules
        self.time = time


def _runner_with_fields(fields):
    runner = EngineRunner.__new__(EngineRunner)
    runner.engine = _FakeEngine({"spatial": _FakeModule(fields)})
    return runner


def test_a_spatial_module_that_did_not_run_yields_nothing():
    """`{}` is the answer. A caller must say so, not substitute."""
    runner = EngineRunner.__new__(EngineRunner)
    runner.engine = _FakeEngine({})
    assert runner.get_field_grids() == {}

    runner.engine = _FakeEngine({"spatial": _FakeModule({})})
    assert runner.get_field_grids() == {}


def test_field_grids_are_the_modules_own_arrays():
    grid = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    runner = _runner_with_fields({"oxygen": _FakeField(grid)})
    out = runner.get_field_grids()

    assert list(out["grids"]) == ["oxygen"]
    np.testing.assert_allclose(out["grids"]["oxygen"], grid)
    assert out["resolution_um"] == 10.0
    assert out["time"] == 2.5


def test_field_grids_are_copies():
    """The solver writes in place every step.

    A view handed to a Streamlit session would change under a page that
    merely reran, and the figure would not match its own caption.
    """
    field = _FakeField(np.zeros((2, 2, 2), dtype=np.float32))
    runner = _runner_with_fields({"oxygen": field})
    out = runner.get_field_grids()

    field.concentration[:] = 99.0
    assert out["grids"]["oxygen"].max() == 0.0, (
        "the returned grid followed the solver -- it is a view, not a copy"
    )


def test_units_are_stated_only_where_the_repo_states_them():
    """A plausible unit invented here is the same class of mistake as a
    plausible field invented in a renderer."""
    runner = _runner_with_fields({
        "oxygen": _FakeField(np.zeros((1, 1, 1))),
        "testosterone": _FakeField(np.zeros((1, 1, 1))),
        "lactate": _FakeField(np.zeros((1, 1, 1))),
        "cytokine": _FakeField(np.zeros((1, 1, 1))),
    })
    units = runner.get_field_grids()["units"]

    assert "mmHg" in units["oxygen"]
    assert units["testosterone"] == "nM"
    # No unit is asserted for these anywhere in the modules engine.
    assert units["lactate"] == "not stated"
    assert units["cytokine"] == "not stated"


def test_the_engines_field_names_do_not_include_vegf():
    """The field viewer offered a VEGF surface. There is no VEGF field.

    ``generate_demo_fields`` computes it as ``5.0 * (1 - oxygen/0.21)``
    -- the oxygen array restated under another name -- and the tab drew
    it beside three others under a heading naming a solver's output.
    """
    from cognisom.modules.signalling import inventory
    names = {s.name.lower() for s in inventory()}
    # Non-vacuous: the inventory must actually hold the six signals, or
    # an empty set would satisfy the assertion below for free.
    assert names == {
        "oxygen", "glucose", "testosterone", "lactate", "ifn_gamma",
        "cytokine",
    }, f"the signal inventory changed: {sorted(names)}"
    assert "vegf" not in names


# ── get_kill_interactions: who killed whom, and where ────────────────

def _kill(cell_id, partner_id, time, step, position, partner_position,
          event_type="cancer_killed"):
    return VisualEvent(
        kind="kill", event_type=event_type, time=time, step=step,
        position=position, cell_id=cell_id, partner_id=partner_id,
        partner_position=partner_position, label="killer killed cell",
    )


class _FakeRecorder:
    def __init__(self, events):
        self.events = events


def _runner_with_events(events):
    runner = EngineRunner.__new__(EngineRunner)
    runner.recorder = _FakeRecorder(events)
    return runner


def test_no_recorder_means_no_edges():
    runner = EngineRunner.__new__(EngineRunner)
    assert runner.get_kill_interactions() == []


def test_the_killer_is_the_source_and_the_dead_cell_the_target():
    """Both kill events put the target in `cell_id` and the killer in
    `killer_id`, which the recorder maps to `partner_id`. Inverting the
    two would draw every arrow backwards and name the victim as the
    killer in the table beside it."""
    runner = _runner_with_events([
        _kill(cell_id=7, partner_id=99, time=1.0, step=20,
              position=(1.0, 2.0, 3.0), partner_position=(1.0, 2.0, 3.0)),
    ])
    edge, = runner.get_kill_interactions()
    assert edge["source"] == 99     # the killer
    assert edge["target"] == 7      # the cell that died
    assert edge["type"] == "killing"
    assert edge["target_position"] == [1.0, 2.0, 3.0]


def test_one_kill_is_one_edge():
    """A T-cell kill emits both `cancer_killed` and
    `cell_killed_by_tcell`, and the recorder maps both to the kill kind.
    Undeduped, a run of nine T-cell kills reports eighteen edges."""
    runner = _runner_with_events([
        _kill(5, 11, 1.0, 20, (4.0, 4.0, 4.0), (4.0, 4.0, 4.0),
              event_type="cancer_killed"),
        _kill(5, 11, 1.0, 20, (4.0, 4.0, 4.0), (4.0, 4.0, 4.0),
              event_type="cell_killed_by_tcell"),
    ])
    assert len(runner.get_kill_interactions()) == 1


def test_an_edge_carries_no_invented_strength():
    """The engine records that a kill happened, not how hard."""
    runner = _runner_with_events([
        _kill(5, 11, 1.0, 20, (4.0, 4.0, 4.0), (4.0, 4.0, 4.0)),
    ])
    edge, = runner.get_kill_interactions()
    assert "strength" not in edge


def test_a_kill_without_both_ids_is_not_an_edge():
    """A half-identified kill cannot be drawn as one. Dropping it beats
    inventing the other end."""
    runner = _runner_with_events([
        _kill(5, None, 1.0, 20, (4.0, 4.0, 4.0), None),
        _kill(None, 11, 2.0, 40, (5.0, 5.0, 5.0), None),
    ])
    assert runner.get_kill_interactions() == []


def test_non_kill_events_are_not_edges():
    runner = _runner_with_events([
        VisualEvent(kind="division", event_type="cell_divided", time=1.0,
                    step=20, position=(0.0, 0.0, 0.0), cell_id=1,
                    partner_id=2),
        VisualEvent(kind="hypoxia", event_type="hypoxia_detected", time=1.0,
                    step=20, cell_id=3),
    ])
    assert runner.get_kill_interactions() == []


# ── The renderer draws what the accessor returns ─────────────────────

CELLS = [
    {"cell_id": 1, "position": (0.0, 0.0, 0.0), "cell_type": "normal"},
    {"cell_id": 2, "position": (10.0, 0.0, 0.0), "cell_type": "cancer"},
]


def _edges(fig):
    """The drawn edges, not the legend.

    The figure also carries one ``mode="lines"`` trace per interaction
    type purely to populate the legend; selecting on the mode alone
    counts that as an edge, which is how a figure with nothing drawn in
    it can still look like it has one.
    """
    return [
        t for t in fig.data
        if getattr(t, "mode", None) == "lines"
        and getattr(t, "showlegend", None) is False
    ]


def test_an_edge_whose_endpoint_has_died_is_still_placed():
    """The whole point. A killed cell is in no later frame and its
    killer has moved on, so a renderer that could only look both ends up
    in the current cell list drew nothing while its title counted every
    kill."""
    renderer = InteractionNetworkRenderer()
    fig = renderer.render_network(
        CELLS,
        [{"source": 404, "target": 405, "type": "killing",
          "source_position": [1.0, 1.0, 1.0],
          "target_position": [2.0, 2.0, 2.0]}],
        layout="spatial",
    )
    assert renderer.dropped_edges == 0
    assert len(_edges(fig)) == 1


def test_an_edge_with_no_coordinate_anywhere_is_counted_not_drawn():
    renderer = InteractionNetworkRenderer()
    fig = renderer.render_network(
        CELLS,
        [{"source": 404, "target": 405, "type": "killing"}],
        layout="spatial",
    )
    assert renderer.dropped_edges == 1
    assert not _edges(fig)


def test_dropped_edges_resets_between_renders():
    """A stale count is worse than none: the caption would report drops
    from a figure the user is no longer looking at."""
    renderer = InteractionNetworkRenderer()
    renderer.render_network(
        CELLS, [{"source": 404, "target": 405, "type": "killing"}],
        layout="spatial",
    )
    assert renderer.dropped_edges == 1
    renderer.render_network(
        CELLS, [{"source": 1, "target": 2, "type": "killing"}],
        layout="spatial",
    )
    assert renderer.dropped_edges == 0


def test_an_absent_strength_is_not_printed_as_a_number():
    """`inter.get("strength", 0.5)` put "(0.50)" in the hover text of
    every edge that had none -- an invented measurement, to two
    decimals, in the one place a reader would look for a real one."""
    renderer = InteractionNetworkRenderer()
    fig = renderer.render_network(
        CELLS, [{"source": 1, "target": 2, "type": "killing"}],
        layout="spatial",
    )
    line, = _edges(fig)
    assert "0.50" not in str(line.text)
    assert "(" not in str(line.text)


def test_a_strength_that_is_there_is_still_shown():
    renderer = InteractionNetworkRenderer()
    fig = renderer.render_network(
        CELLS,
        [{"source": 1, "target": 2, "type": "paracrine", "strength": 0.75}],
        layout="spatial",
    )
    line, = _edges(fig)
    assert "0.75" in str(line.text)


def test_the_force_layout_counts_what_it_cannot_place():
    """A spring layout places NODES. A node absent from the cell map has
    no slot, and no coordinate on the edge can give it one."""
    renderer = InteractionNetworkRenderer()
    renderer.render_network(
        CELLS,
        [{"source": 404, "target": 405, "type": "killing",
          "source_position": [1.0, 1.0, 1.0],
          "target_position": [2.0, 2.0, 2.0]}],
        layout="force",
    )
    assert renderer.dropped_edges == 1
