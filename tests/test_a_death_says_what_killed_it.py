"""Every death a run reports can be traced to the mechanism that caused it.

The platform's central claim is that a result decomposes into named
causes a scientist can inspect. The engine has always emitted the cause
-- ``_kill_cell(cell_id, cause=...)`` names it at the moment of death --
but nothing carried it out to a reader, so the claim was true of the
code and invisible to anyone using it.

These tests assert the CLAIMS of that readout, not its numbers:

  * a death's cause survives the trip from the engine to the caller,
  * the breakdown RECONCILES with the engine's own death count, and
  * a departure is not counted as a death.

The reconciliation is the one that matters. A breakdown that is merely
"a count of some events" can lose a mechanism silently and still look
plausible; one that must sum to a total computed independently, by the
module itself, cannot. If a new way to die is added and its cause is
not surfaced, these fail rather than quietly under-report it.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.core.event_bus import EventTypes  # noqa: E402
from cognisom.dashboard.engine_runner import (  # noqa: E402
    DEATH_CAUSE_LABELS,
    DEPARTURE_CAUSES,
)

MODS = {"cellular": True, "spatial": True, "vascular": True, "ar_signaling": True,
        "immune": False, "lymphatic": False, "molecular": False, "epigenetic": False,
        "circadian": False, "morphogen": False, "cell_mechanics": False}


def _run(scenario, hours, seed=11, **enabled):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours, scenario=scenario,
                          modules_enabled={**MODS, **enabled})
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


@pytest.fixture(scope="module")
def castrate():
    """Androgen withdrawal: the one scenario that kills for a named,
    drug-attributable reason, which is what the claim is about."""
    return _run("Androgen Deprivation", 72.0)


def _cellular_state(runner):
    return runner.engine.modules["cellular"].get_state()


# ── the readout exists and agrees with the engine ────────────────────


@pytest.mark.slow
def test_the_breakdown_sums_to_the_engines_own_death_count(castrate):
    """The guard. Not 'some deaths have causes' -- ALL of them do."""
    by_cause = castrate.deaths_by_cause()
    assert by_cause, "a 72 h castration run killed nothing; the fixture is wrong"
    assert sum(by_cause.values()) == _cellular_state(castrate)["total_deaths"], (
        "the per-cause breakdown and the engine's own total disagree, so a "
        "mechanism is being dropped or a departure counted as a kill",
        by_cause)


@pytest.mark.slow
def test_the_drugs_kill_is_named_as_the_drugs(castrate):
    """Androgen withdrawal is reported under its own name, not folded
    into a general death count. This IS the 'why the drug works' claim."""
    by_cause = castrate.deaths_by_cause()
    assert by_cause.get("androgen_withdrawal", 0) > 0
    assert by_cause["androgen_withdrawal"] == (
        _cellular_state(castrate)["androgen_withdrawal_deaths"]), (
        "the drug's kill count read off the events disagrees with the "
        "module's own counter")


@pytest.mark.slow
def test_only_cancer_cells_die_of_the_drug(castrate):
    """Westin 1995 and Page 2006: benign epithelium is spared. The
    per-type split has to carry that, or the breakdown would let a
    normal-cell death hide under the drug's name."""
    normal = castrate.deaths_by_cause(cell_type="normal")
    assert normal.get("androgen_withdrawal", 0) == 0, normal
    cancer = castrate.deaths_by_cause(cell_type="cancer")
    assert cancer.get("androgen_withdrawal", 0) == (
        castrate.deaths_by_cause()["androgen_withdrawal"])


@pytest.mark.slow
def test_a_cause_is_a_word_the_engine_actually_emitted(castrate):
    """No invented categories: every key came off a CELL_DIED payload."""
    emitted = {(e["data"] or {}).get("cause", "unknown")
               for e in castrate.event_log
               if e["event"] == EventTypes.CELL_DIED}
    assert set(castrate.deaths_by_cause()) <= emitted


# ── a departure is not a death ───────────────────────────────────────


@pytest.mark.slow
def test_a_departure_is_not_counted_as_a_death(castrate):
    """``depart_cell`` rides on CELL_DIED for a cell that is alive when
    it leaves. Its own docstring warns a filtering listener to treat
    'intravasation' as a departure, and this asserts we did."""
    assert "intravasation" in DEPARTURE_CAUSES
    assert not (set(castrate.deaths_by_cause()) & DEPARTURE_CAUSES)


def test_a_departing_cell_lands_in_departures_and_not_in_deaths():
    """Drive the path directly, since the shipped ring run has no
    lymphatic and so departs nobody: without this the exclusion above
    would pass on a run where it was never exercised."""
    from cognisom.dashboard.engine_runner import EngineRunner

    # MODS, not the default module set, and NOT merely for speed. Omitting
    # modules_enabled runs every default-enabled module, which spawns
    # worker threads (BLAS via numpy/scipy, TensorFlow via the predictor).
    # This file sorts second in the suite, so that ran immediately before
    # test_a_drug_selects_for_the_resistant_subclone and
    # test_a_run_can_name_the_neoantigen_its_t_cells_target -- both of
    # which fork a multiprocessing pool. Forking a process that already
    # has threads is unsafe: on Linux, where fork is the default start
    # method, four of those tests hung in _handle_results until
    # pytest-timeout killed them, while macOS passed because its default
    # start method is spawn. The departure claim needs the cellular
    # module and nothing else, so the narrow set is also the correct one.
    runner = EngineRunner(tissue="ring", dt=0.05, duration=0.1,
                          modules_enabled=MODS)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    cellular = runner.engine.modules["cellular"]
    before_deaths = runner.deaths_by_cause()
    before_total = cellular.total_deaths

    cell_id = next(iter(cellular.cells))
    cellular.depart_cell(cell_id, destination="lymphatic")
    # emit() only QUEUES; nothing is delivered until the bus drains, so
    # without this the departure would never reach the log and the
    # assertions below would pass on an event that was never seen.
    runner.engine.event_bus.process_events()

    assert runner.departures_by_destination() == {"lymphatic": 1}
    assert runner.deaths_by_cause() == before_deaths, (
        "a cell that left the tissue was counted as killed")
    assert cellular.total_deaths == before_total, (
        "the engine itself does not count a departure as a death, so "
        "neither may the breakdown")


# ── the lineage carries it too ───────────────────────────────────────


@pytest.mark.slow
def test_the_lineage_records_what_each_dead_cell_died_of(castrate):
    """A node with a death time must say what ended it; one still alive
    must not claim a cause."""
    nodes = castrate.get_lineage()["nodes"]
    dead = [n for n in nodes if n["death_time"] is not None]
    assert dead, "nothing died, so this proves nothing"
    assert all(n["death_cause"] for n in dead), (
        "a cell died in the lineage without a recorded cause")
    assert all(n["death_cause"] is None
               for n in nodes if n["death_time"] is None)


# ── display ──────────────────────────────────────────────────────────


@pytest.mark.slow
def test_every_cause_the_run_produced_has_a_plain_english_label(castrate):
    """A page that silently drops an unlabelled cause would hide a
    mechanism. The label table has to keep up with the engine."""
    missing = set(castrate.deaths_by_cause()) - set(DEATH_CAUSE_LABELS)
    assert not missing, (
        f"these causes are emitted by a shipped run but have no label: "
        f"{sorted(missing)} -- add them to DEATH_CAUSE_LABELS")


def test_nothing_ran_means_nothing_claimed():
    """Before a run there is no breakdown, rather than a confident zero
    that reads like 'nothing died'."""
    from cognisom.dashboard.engine_runner import EngineRunner
    assert EngineRunner(tissue="ring", duration=1,
                        modules_enabled=MODS).deaths_by_cause() == {}


# ── the export carries it, not only the page ─────────────────────────


def test_the_downloaded_summary_names_the_mechanisms_too():
    """A number read off a downloaded file has to be able to say what
    produced it. The page's breakdown is useless to someone quoting the
    run from ``sim_summary.json``, so the export carries the same keys.

    Asserted against the source because the dict is built inside a
    Streamlit callback that needs a browser session to run; this is the
    only place the claim is checkable without one. It is still the
    claim and not a measurement: if the export stops naming causes,
    this fails.
    """
    import ast
    from pathlib import Path

    page = (Path(__file__).resolve().parent.parent / "cognisom" /
            "dashboard" / "_pages" / "3_simulation.py")
    tree = ast.parse(page.read_text())

    wanted = {"deaths_by_cause", "cancer_deaths_by_cause",
              "departures_by_destination", "total_divisions"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = {k.value for k in node.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        if "scenario" in keys and "total_events" in keys:
            assert wanted <= keys, (
                "the exported run summary dropped the death breakdown: "
                f"missing {sorted(wanted - keys)}")
            return
    raise AssertionError(
        "could not find the run-summary dict in 3_simulation.py; if the "
        "export was restructured, re-point this test at it rather than "
        "deleting it")
