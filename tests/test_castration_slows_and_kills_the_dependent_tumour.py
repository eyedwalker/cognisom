"""Androgen withdrawal reaches cancer-cell fate: slower cycling for all,
death for the dependent third, nothing for normal epithelium.

The anchor is human and verified: Westin et al. 1995 (Am J Pathol
146:1368, PMID 7778676) biopsied 18 prostatic tumours the day before
and seven days after castration -- proliferation (Ki-67) fell in 15,
the apoptotic index rose in 6 (the grade 1-2 ones, "negative for p53,
c-myc, and Bcl-2 or contained only few Bcl-2- or c-myc-positive tumor
cells before therapy" -- the OR is the abstract's, and this docstring
used to quote only its first half), and 3 were unaffected. Page 2006
(PMID 16882745) found benign
epithelium's proliferation and apoptosis unchanged 28 days in. The
magnitudes here are estimates and the module says so; the directions,
the split and the sparing of normal cells are the paper's.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.core.event_bus import EventTypes  # noqa: E402
from cognisom.modules import cellular_module as cm  # noqa: E402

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
def baseline():
    # 72 h, not 96: at 96 the untreated arm reaches 2,560 cells and the
    # batched AR solve made this fixture 106 s against the suite's 120 s
    # per-test timeout -- it passed alone and timed out under full-suite
    # load. 72 h keeps every claim below (640 against 41 cancer cells,
    # two withdrawal deaths) at half the cost.
    return _run("Baseline", 72.0)


@pytest.fixture(scope="module")
def castrate():
    return _run("Androgen Deprivation", 72.0)


def _state(runner):
    return runner.engine.modules["cellular"].get_state()


# ── an intact run is untouched ─────────────────────────────────────


@pytest.mark.slow
def test_an_intact_run_divides_exactly_as_it_did_without_the_coupling():
    """Same seed, AR module on and off: identical counts. The dead band
    (AR_INTACT_ABOVE) is what makes this exact rather than close."""
    with_ar = _run("Baseline", 24.0)
    without = _run("Baseline", 24.0, ar_signaling=False)
    for key in ("n_cancer", "n_normal", "total_divisions", "total_deaths"):
        assert _state(with_ar)[key] == _state(without)[key], key
    assert _state(with_ar)["androgen_withdrawal_deaths"] == 0


@pytest.mark.slow
def test_baseline_cancer_outgrows_its_host_tissue_but_keeps_only_a_third(
        baseline):
    """Cancer outgrows normal tissue -- while losing most of what it makes.

    This used to assert six clean doublings, 10 -> 640: a 12 h period
    over 72 h with nothing ever dying. That was an artefact of a tumour
    with no loss term. Since 2026-12-21 cancer cells are lost to the
    tumour's own turnover at CANCER_CELL_LOSS_FACTOR = 0.667 (Steel's F,
    derived from this repo's own PROfound-calibrated growth rate), so
    roughly a third of each doubling survives and the same 72 h gives
    10 -> 44. Six doublings' worth of DIVISION still happens; most of it
    is simply lost again, which is what a tumour does.

    The normal half is unchanged and still the contrast that matters.
    division_time_normal is 90 h, carrying the measured normal:cancer
    turnover ratio of 7.5:1 -- normal prostate epithelium labels at
    0.12% against adenocarcinoma's 0.90% (Meyer 1982, PMID 6185700).
    Over 72 h a normal cell divides at most once, and only those seeded
    old enough to reach 90 h do: 80 + 61. Normal epithelium carries NO
    loss term (see NORMAL_CELL_LOSS_FACTOR), so that number did not move.

    The claim is the contrast, with the counts beside it: the tumour
    outgrows its host tissue even after losing two thirds of its own
    production.
    """
    s = _state(baseline)
    # MEASURED 2026-12-21: 44. The claim is that it grew, and that
    # growth is far below the lossless 640 it used to reach.
    assert s["n_cancer"] > 10, s["n_cancer"]
    assert s["n_cancer"] < 10 * 2 ** 6, (
        "the tumour reached its lossless ceiling, so the loss term is "
        "not running", s["n_cancer"])
    assert s["n_cancer"] == 44

    assert s["n_normal"] == 141, (
        "normal epithelium moved; it carries no loss term and should be "
        "untouched by the cell-loss work", s["n_normal"])

    # The tumour still outgrows its host, which is the behaviour. It no
    # longer does so 4.5-fold, because two thirds of its production is
    # lost: 44/141 against the old 640/141.
    assert (s["n_cancer"] / 10.0) > (s["n_normal"] / 80.0), (
        "the tumour no longer outgrows normal tissue relative to seed",
        s["n_cancer"], s["n_normal"])
    assert s["androgen_withdrawal_deaths"] == 0


# ── castration: slower, deadlier for a third, normal cells spared ──


@pytest.mark.slow
def test_castration_slows_the_tumour_and_spares_normal_epithelium(baseline, castrate):
    """Castration holds the tumour down while the untreated arm grows.

    What changed on 2026-12-21, and why it is a better result rather
    than a weaker one: with a loss term running, castration no longer
    merely SLOWS growth, it tips the balance into net regression. The
    drug lengthens the cycle (Westin 1995: Ki-67 fell) while turnover
    carries on at the rate the tumour had already established, so the
    tumour stops replacing what it loses. That is what androgen
    deprivation does to a hormone-naive patient, and here it emerges
    from the balance rather than being applied as an effect.

    The old assertions encoded the lossless world: castrated < 10% of
    an untreated arm that reached 640, and `n_cancer > 10` because a
    tumour with no way to die could only ever grow. Both are artefacts
    of F = 0.
    """
    b, c = _state(baseline), _state(castrate)

    # MEASURED 2026-12-21: castrate 9 against baseline 44.
    assert c["n_cancer"] < b["n_cancer"], (c["n_cancer"], b["n_cancer"])
    assert c["n_cancer"] <= 10, (
        "castration no longer holds the tumour at or below its seed; "
        "with turnover running and division suppressed it should not "
        "grow", c["n_cancer"])
    assert c["n_cancer"] > 0, (
        "castration wiped the tumour out entirely. Westin 1995 found "
        "3 of 18 tumours unaffected and apoptosis up in only 6 -- "
        "androgen withdrawal is not curative and must not be modelled "
        "as if it were")

    assert c["n_normal"] == b["n_normal"], "Page 2006: benign epithelium is unchanged"
    assert c["total_divisions"] < b["total_divisions"]


@pytest.mark.slow
def test_only_dependent_cells_die_of_withdrawal_and_only_under_withdrawal(baseline, castrate):
    assert _state(baseline)["androgen_withdrawal_deaths"] == 0
    withdrawn = [e for e in castrate.event_log
                 if e["event"] == EventTypes.CELL_DIED and e["data"].get("cause") == "androgen_withdrawal"]
    assert len(withdrawn) == _state(castrate)["androgen_withdrawal_deaths"] > 0
    assert all(e["data"]["cell_type"] == "cancer" for e in withdrawn)


@pytest.mark.slow
def test_the_response_unfolds_over_days_not_steps(castrate):
    """The response is gradual, not a step at t=0.

    AR-DHT decays with a 20 h time constant: signalling leaves the dead
    band within two hours and reaches its castrate floor over days. So
    day one still shows net growth -- the drug has not fully arrived --
    and the third day grows less than the first.

    The day-1 band was 1.5-4.0x when the tumour had no loss term and
    could only ever grow. With turnover running, the same partial
    suppression nets out at 1.10x: still growth, because the drug is
    not yet at its floor, but most of the first day's division is now
    offset. MEASURED 2026-12-21. The claim -- gradual, not instant --
    is unchanged and is what the band is for; only its width moved.
    """
    ts = castrate.get_time_series()
    t = np.asarray(ts["time"]); n = np.asarray(ts["n_cancer"], float)
    day1 = n[np.searchsorted(t, 24.0)] / n[0]
    day3 = n[-1] / n[np.searchsorted(t, 48.0)]
    assert day1 > 1.0, (
        f"day-1 growth {day1:.2f}x -- the tumour was already shrinking on "
        f"day one, so the response is a step rather than the measured "
        f"20 h decay")
    assert day1 < 2.0, (
        f"day-1 growth {day1:.2f}x -- castration has barely touched the "
        f"first day, so either the AR decay or the loss term is not running")
    assert day3 < day1, "growth has slowed by the third day"


# ── the dependent third ────────────────────────────────────────────


def test_a_third_of_cancer_cells_are_dependent_deterministically_and_clonally():
    module = cm.CellularModule({"n_normal_cells": 0, "n_cancer_cells": 0})
    ids = [module.add_cell(position=np.array([10.0 * i, 10.0, 10.0]), cell_type="cancer") for i in range(30)]
    dependent = [i for i in ids if module.cells[i].ar_dependent]
    assert len(dependent) == 10
    # a second module with the same ids makes the same choice: no RNG
    again = cm.CellularModule({"n_normal_cells": 0, "n_cancer_cells": 0})
    ids2 = [again.add_cell(position=np.array([10.0 * i, 10.0, 10.0]), cell_type="cancer") for i in range(30)]
    assert [again.cells[i].ar_dependent for i in ids2] == [module.cells[i].ar_dependent for i in ids]
    normal = module.add_cell(position=np.array([1.0, 1.0, 1.0]), cell_type="normal")
    assert module.cells[normal].ar_dependent is False
    parent = dependent[0]
    module._divide_cell(parent)
    daughter = max(module.cells)
    assert module.cells[daughter].ar_dependent is True


def test_unlinked_the_cellular_module_cannot_see_androgen():
    module = cm.CellularModule({"n_normal_cells": 0, "n_cancer_cells": 0})
    assert module._ar_suppression(0) is None
