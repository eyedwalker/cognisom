"""The tumour this engine grows loses no cells, and that puts it outside
every published measurement of prostate cancer.

A growing tumour is a balance of two things: cells made, and cells lost.
Steel's cell loss factor states the balance as one number,

    F = 1 - Tpot / Td

where ``Tpot`` is how fast the tumour would double if nothing died and
``Td`` is how fast it actually doubles. Equivalently, over a run,

    F = deaths / divisions

which is the form used here because the engine counts both directly.

In human prostate cancer F is large. Zharinov 2019 (below) measured a
median of 98.2% across 109 patients: for every hundred cells the tumour
makes, about ninety-eight are lost again. It is graded by stage -- 99.05%
local, 98.80% locally advanced, 90.65% metastatic -- and the lowest
median in any stratum of that study, in any of its three groupings, is
88.95%.

**This engine's F is zero.** Not low -- zero. ``DEATH_CAUSE_LABELS``
carries three ways to die: oxygen starvation, the androgen-withdrawal
drug, and an immune cell. An untreated, well-perfused tumour with the
immune module off is subject to none of them, so nothing opposes
division at all. Measured 2026-12-21 on the measured clock, 30 simulated
days, immune off: 80 cancer cells became 118 and **nothing died**.

Why this matters beyond realism: the roadmap's patient outcome model is
a tumour-size equation whose single free constant is calibrated to
PROfound's control arm. The stated goal is for tumour burden to come
from the cell-level simulation instead. It cannot while the simulation
has no loss term -- the engine's own nominal proliferation already
outruns that calibration, and with nothing subtracted the gap can only
widen.

These tests assert the CLAIMS, not a tuning:

  * the engine has no cause of death that an untreated tumour is subject to,
  * its cell loss factor is below every published prostate stratum,
  * its nominal proliferation outruns the model's own clinical constant,
  * and the published range is recorded as DERIVED, not measured.

The last one is a provenance guard. Zharinov's F was not observed; it
was computed from Ki-67 against a growth rate taken from PSA doubling
time. PSA kinetics are not volume kinetics, so this range must not be
quoted as a measurement, nor compared directly against the repo's
RECIST-volume constant. If someone later launders it into one, the test
that pins the caveat fails.

When a loss mechanism is added, these tests are the thing it has to
move. They are written so that it cannot be satisfied by making the
numbers agree while leaving the mechanism absent.

Source
------
Zharinov GM, Bogomolov OA, Neklasova NY, Anisimov VN. Prognostic value
of tumor growth kinetic parameters in prostate cancer patients.
Oncotarget. 2019;10(49):5020-5027. PMID 31489112, PMC6707944.
Full text read 2026-12-21; the figures below are quoted from it, not
from a search summary.
"""

from __future__ import annotations

import io
import math
from contextlib import redirect_stdout

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.dashboard.engine_runner import (  # noqa: E402
    DEATH_CAUSE_LABELS,
    DEPARTURE_CAUSES,
)
from cognisom.modules.cellular_module import (  # noqa: E402
    MEASURED_DIVISION_HOURS,
)
from cognisom.genomics.treatment_simulator import (  # noqa: E402
    CALIBRATED_GROWTH_RATE_PER_DAY,
)

# ── Zharinov 2019, quoted from the full text ────────────────────────

#: Median cell loss factor across all 109 patients, and its IQR.
ZHARINOV_CLF_MEDIAN_PERCENT = 98.2
ZHARINOV_CLF_IQR_PERCENT = (91.03, 99.40)

#: Table 2 -- median CLF by stage (Kruskal-Wallis p = 1e-5).
ZHARINOV_CLF_BY_STAGE_PERCENT = {
    "local": 99.05,
    "locally_advanced": 98.80,
    "metastatic": 90.65,
}

#: The LOWEST median CLF in any stratum of any of the study's three
#: groupings (by stage, by Gleason score, by initial PSA). It is the
#: by-PSA >=100.1 ng/ml group. Used as the floor below which the engine
#: is outside the published evidence entirely.
ZHARINOV_LOWEST_STRATUM_CLF_PERCENT = 88.95

#: Ki-67 across the cohort, for context: the engine's 'measured' clock
#: is a labelling-index turnover, so proliferation is already accounted
#: for. The gap this file is about is on the DEATH side only.
ZHARINOV_KI67_MEDIAN_PERCENT = 10.52

#: How that CLF was obtained. NOT an observation -- see the module
#: docstring. Pinned so the provenance cannot be quietly upgraded.
ZHARINOV_CLF_PROVENANCE = "derived from Ki-67 against a PSA-doubling-time growth rate"

#: Causes of death the engine can actually emit, excluding the
#: not-a-death departure and the unknown bucket.
_REAL_DEATH_CAUSES = frozenset(DEATH_CAUSE_LABELS) - DEPARTURE_CAUSES - {"unknown"}

#: Of those, the ones an UNTREATED, well-perfused, immune-free tumour
#: could be subject to. The point of this file is that it is empty.
_CAUSES_AN_UNTREATED_PERFUSED_TUMOUR_FACES: frozenset = frozenset()

MODS = {"cellular": True, "spatial": True, "vascular": True, "ar_signaling": True,
        "immune": False, "lymphatic": False, "molecular": False, "epigenetic": False,
        "circadian": False, "morphogen": False, "cell_mechanics": False}


def _run(scenario, hours, seed=11, **kw):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours,
                          scenario=scenario, modules_enabled=MODS, **kw)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


def _cellular_state(runner):
    return runner.engine.modules["cellular"].get_state()


def _cell_loss_factor(runner) -> float:
    """F = deaths / divisions, the run's own cell loss factor.

    Steel's F compares potential with actual doubling; over a run with
    counted births and deaths the same quantity is the share of what was
    made that was then lost. Returns 0.0 for a run in which nothing
    divided, which is itself a failure the callers assert against.
    """
    state = _cellular_state(runner)
    divisions = int(state.get("total_divisions", 0))
    deaths = int(state.get("total_deaths", 0))
    if divisions == 0:
        return 0.0
    return deaths / divisions


# ── the structural claim: nothing can die ───────────────────────────


def test_an_untreated_perfused_tumour_has_no_available_cause_of_death():
    """The whole finding, with no run needed.

    The engine knows three ways for a cell to die. Oxygen starvation
    needs a cell far from a capillary; androgen withdrawal needs the
    drug; immune_killed needs the immune module. Remove all three and
    the set of things that can kill a cancer cell is empty -- there is
    no spontaneous apoptosis, no necrosis, no anoikis, no exfoliation.
    """
    assert _REAL_DEATH_CAUSES == {"hypoxia", "androgen_withdrawal",
                                  "immune_killed"}, (
        "the engine's causes of death changed; if a baseline cell-loss "
        "mechanism was added, this file's premise is out of date and the "
        "tests below should now FAIL", sorted(_REAL_DEATH_CAUSES))

    treatment_or_oxygen_or_immunity = {"hypoxia", "androgen_withdrawal",
                                       "immune_killed"}
    assert _REAL_DEATH_CAUSES - treatment_or_oxygen_or_immunity == set(), (
        "a cause exists that is none of oxygen, a drug or an immune cell "
        "-- that would be the baseline loss term this file says is missing")

    assert _CAUSES_AN_UNTREATED_PERFUSED_TUMOUR_FACES == frozenset(), (
        "an untreated, well-perfused, immune-free tumour now faces a "
        "cause of death; update this file")


def test_the_engines_nominal_proliferation_outruns_its_own_clinical_constant():
    """Arithmetic, exact, no run.

    The 'measured' clock divides a cancer cell every 1111 h. With no
    loss that IS the population doubling time, so it is Tpot. The
    outcome model's own constant says a clinical tumour doubles far more
    slowly. The ratio is what any loss term has to absorb.
    """
    tpot_hours = MEASURED_DIVISION_HOURS["cancer"]
    tpot_days = tpot_hours / 24.0
    nominal_growth_per_day = math.log(2) / tpot_days

    assert nominal_growth_per_day > CALIBRATED_GROWTH_RATE_PER_DAY, (
        "the engine's unopposed proliferation no longer outruns the "
        "clinical calibration; the premise of the cell-loss work changed")

    ratio = nominal_growth_per_day / CALIBRATED_GROWTH_RATE_PER_DAY
    # Measured 2026-12-21: Tpot 46.29 d -> 0.014974 /day against the
    # model's 0.004991 /day. Pinned beside the claim, not as the claim.
    assert ratio == pytest.approx(3.0, abs=0.1), ratio

    # The loss factor that would reconcile them, by Steel's F.
    implied_f = 1.0 - CALIBRATED_GROWTH_RATE_PER_DAY / nominal_growth_per_day
    assert implied_f == pytest.approx(0.667, abs=0.01), implied_f

    # ...and even that is below every published prostate stratum, which
    # is a measure mismatch, not an error: the repo's constant is a
    # RECIST volume rate and Zharinov's is PSA-derived. Recorded so the
    # two are never silently reconciled into one number.
    assert implied_f * 100 < ZHARINOV_LOWEST_STRATUM_CLF_PERCENT


# ── the provenance guard ────────────────────────────────────────────


def test_the_published_cell_loss_range_is_recorded_as_derived_not_measured():
    """Zharinov's F was computed, not observed. Keep it that way."""
    assert "derived" in ZHARINOV_CLF_PROVENANCE
    assert "PSA" in ZHARINOV_CLF_PROVENANCE, (
        "the provenance no longer records that the growth rate behind "
        "this number is a PSA doubling time; without that, the range "
        "reads as a volume measurement and invites a direct comparison "
        "with CALIBRATED_GROWTH_RATE_PER_DAY, which is a RECIST rate")

    lo, hi = ZHARINOV_CLF_IQR_PERCENT
    assert lo < ZHARINOV_CLF_MEDIAN_PERCENT < hi
    assert ZHARINOV_LOWEST_STRATUM_CLF_PERCENT < min(
        ZHARINOV_CLF_BY_STAGE_PERCENT.values())

    # Cell loss falls as stage advances -- the study's p = 1e-5 trend.
    assert (ZHARINOV_CLF_BY_STAGE_PERCENT["local"]
            > ZHARINOV_CLF_BY_STAGE_PERCENT["locally_advanced"]
            > ZHARINOV_CLF_BY_STAGE_PERCENT["metastatic"]), (
        "the stage gradient inverted; a loss term keyed to stage would "
        "now push the wrong way")


# ── the measured claim: a run loses nothing ─────────────────────────


@pytest.fixture(scope="module")
def untreated():
    """Baseline, immune off, nothing to kill a cell."""
    return _run("Baseline", 72.0)


@pytest.mark.slow
def test_an_untreated_tumour_divides_and_loses_nothing(untreated):
    state = _cellular_state(untreated)
    divisions = int(state.get("total_divisions", 0))
    deaths = int(state.get("total_deaths", 0))

    assert divisions > 0, (
        "nothing divided in 72 h, so this run cannot say anything about "
        "the balance between division and loss; the fixture is wrong")

    assert deaths == 0, (
        "something died in an untreated, immune-free, well-perfused run. "
        "If a baseline loss mechanism was added, that is the point of "
        "this work -- update this file's premise", untreated.deaths_by_cause())


@pytest.mark.slow
def test_the_cell_loss_factor_is_below_every_published_prostate_stratum(
        untreated):
    """The headline. F = deaths/divisions against Zharinov's floor."""
    f_percent = _cell_loss_factor(untreated) * 100.0

    assert f_percent < ZHARINOV_LOWEST_STRATUM_CLF_PERCENT, (
        f"the run's cell loss factor is {f_percent:.2f}%, at or above the "
        f"lowest published prostate stratum "
        f"({ZHARINOV_LOWEST_STRATUM_CLF_PERCENT}%). If a loss mechanism "
        f"now exists, this file has done its job and should be rewritten "
        f"to assert the new balance instead.")

    # Measured 2026-12-21: exactly zero. Pinned beside the claim.
    assert f_percent == pytest.approx(0.0, abs=1e-9), (
        "the loss factor is no longer exactly zero -- some mechanism is "
        "removing cells; say which", untreated.deaths_by_cause())
