"""The tumour loses a sourced share of what it makes, and treatment
shows up as the balance tipping rather than as an effect applied.

A growing tumour is a balance of cells made and cells lost. Steel states
it as one number, the cell loss factor

    F = 1 - Tpot / Td = deaths / divisions

Until 2026-12-21 this engine's F was ZERO. ``DEATH_CAUSE_LABELS`` held
three ways to die -- oxygen starvation, the androgen-withdrawal drug, an
immune cell -- and an untreated, well-perfused tumour with the immune
module off faced none of them. Measured on the measured clock over 30
simulated days: 80 cancer cells became 118 and nothing died. The tumour
kept everything it made, which is true of no tumour.

``CANCER_CELL_LOSS_FACTOR`` is the loss term, and these tests are about
whether it does what it says.

What is asserted here
---------------------
  * the mechanism exists and names itself in the death breakdown,
  * the REALIZED F matches the one asked for -- the hard part, see below,
  * the hazard is a ratio, so it is zero before the tumour has divided,
  * normal epithelium carries no loss term, deliberately,
  * androgen deprivation tips the balance to regression, and
  * the published prostate range keeps its provenance.

Why the realized F is the test that matters
-------------------------------------------
Scaling the hazard by the NOMINAL period ``1 / division_time`` looks
right and is wrong. Division is gated three times over -- by age, by
room (``_division_permitted`` refuses to divide into confluent tissue),
and by AR suppression -- while a death hazard is memoryless and gated by
none of them. Measured 2026-12-21 on the section tissue, that version
produced 304 deaths against 314 divisions: F = 0.968 where 0.667 was
asked for. Deaths hit their target and births ran at 62% of nominal.

The hazard is therefore scaled by the birth rate the population is
actually achieving. ``test_the_realized_loss_factor_is_the_one_asked_for``
is what would catch a return to the nominal form, and it is the reason
this file runs the engine at all rather than testing the hazard formula
alone.

What is NOT claimed
-------------------
That the engine's growth rate independently reproduces the clinical one.
It cannot: ``CANCER_CELL_LOSS_FACTOR`` was DERIVED from exactly that
constant, so agreement is arithmetic, not evidence. The non-trivial
claim is only that the mechanism delivers the F it was given once every
gate in the engine has had its say -- which the first implementation did
not. Independent validation would need a growth rate the loss factor was
not derived from.

That any single run realizes F. It is delivered IN EXPECTATION over a
growth phase, and ``test_the_realized_loss_factor_is_the_one_asked_for``
asks for more than 50 divisions before it will measure the ratio at all.
Measured across the engine on 2026-12-21: untreated ring 48 h 0.679, the
section fixture below 0.684, the Hypoxia preset 0.667 (on 3 divisions),
androgen deprivation over 72 h 0.875, the enzalutamide subclone arm
0.467, a 6 h slab 1.18. Two reasons, both worth knowing before reading
one run's ratio as a result:

  * Few divisions, wide ratio. Three divisions can only ever give 0,
    1/3, 2/3 or 1.
  * Under SUSTAINED suppression the ratio drifts ABOVE F, because
    ``cancer_divisions`` stops growing while ``cancer_cell_hours`` does
    not, so the historical birth rate keeps being charged against a
    tumour that has stopped making cells. The direction is the one the
    biology wants -- a castrated tumour regresses -- but it arrives
    partly as an artefact of a cumulative estimator, and a windowed one
    would need a window length nothing sources.

Sources
-------
Zharinov GM et al. Prognostic value of tumor growth kinetic parameters
in prostate cancer patients. Oncotarget 2019;10(49):5020-5027.
PMID 31489112, PMC6707944. Full text read 2026-12-21.
Steel's F = 1 - Tpot/Td.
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
    CANCER_CELL_LOSS_FACTOR,
    MEASURED_DIVISION_HOURS,
    NORMAL_CELL_LOSS_FACTOR,
)
from cognisom.genomics.treatment_simulator import (  # noqa: E402
    CALIBRATED_GROWTH_RATE_PER_DAY,
)

# ── Zharinov 2019, quoted from the full text ────────────────────────

ZHARINOV_CLF_MEDIAN_PERCENT = 98.2
ZHARINOV_CLF_IQR_PERCENT = (91.03, 99.40)
ZHARINOV_CLF_BY_STAGE_PERCENT = {
    "local": 99.05, "locally_advanced": 98.80, "metastatic": 90.65,
}
#: Lowest median F in any stratum of any of the study's three groupings.
ZHARINOV_LOWEST_STRATUM_CLF_PERCENT = 88.95
#: How that F was obtained. NOT an observation.
ZHARINOV_CLF_PROVENANCE = "derived from Ki-67 against a PSA-doubling-time growth rate"

MODS = {"cellular": True, "spatial": True, "vascular": True, "ar_signaling": True,
        "immune": False, "lymphatic": False, "molecular": False,
        "epigenetic": False, "circadian": False, "morphogen": False,
        "cell_mechanics": False}


def _run(scenario, hours, tissue="section", seed=11, **ov):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue=tissue, dt=0.05, duration=hours,
                          scenario=scenario, modules_enabled=MODS, **ov)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


def _cellular(runner):
    return runner.engine.modules["cellular"]


def _cancer_balance(runner):
    """(cancer divisions, cancer deaths) for a finished run."""
    mod = _cellular(runner)
    deaths = sum(runner.deaths_by_cause(cell_type="cancer").values())
    return int(mod.cancer_divisions), int(deaths)


# ── the mechanism exists and names itself ───────────────────────────


def test_the_tumours_own_turnover_is_a_named_cause_of_death():
    """A loss that cannot be named cannot be audited."""
    real = frozenset(DEATH_CAUSE_LABELS) - DEPARTURE_CAUSES - {"unknown"}
    assert "cell_loss" in real, (
        "the baseline loss term has no label, so it would land in the "
        "'unknown' bucket of the death breakdown", sorted(real))
    assert real == {"hypoxia", "androgen_withdrawal", "immune_killed",
                    "cell_loss"}, sorted(real)


def test_a_cell_lost_to_turnover_says_so_on_its_own_death_event():
    """The label existing is only half of it: the ENGINE has to emit it.

    This test exists because of a mutation that survived. Changing
    ``_kill_cell(cell_id, cause='cell_loss')`` to ``cause='unknown'``
    passed every fast test in this file -- the label above is a fact
    about a dict, not about the engine -- and was caught only by
    ``test_the_death_breakdown_still_reconciles``, which is marked slow
    and is therefore excluded from the fast CI lane. A mechanism whose
    auditability is guarded only outside the lane that runs on every
    push is guarded weakly.

    Four cancer cells, one division behind them and a birth rate at the
    1 / division_time ceiling, so the hazard is the maximum the term can
    produce and a loss lands within a few simulated hours. Anoxia is
    switched off because there are no vessels here and it would
    otherwise be the first cause to fire.
    """
    from cognisom.core.event_bus import EventTypes
    from cognisom.modules.cellular_module import CellularModule

    mod = CellularModule(config={"n_normal_cells": 0, "n_cancer_cells": 4})
    with redirect_stdout(io.StringIO()):
        mod.initialize()
    mod.anoxic_death_per_hour = 0.0

    seen = []
    mod.emit_event = lambda evt, data: seen.append((evt, data))

    mod.cancer_divisions, mod.cancer_cell_hours = 1, 1e-6
    np.random.seed(0)
    causes = []
    for _ in range(40):
        mod.update(1.0)
        causes = [d.get("cause") for evt, d in seen
                  if evt == EventTypes.CELL_DIED]
        if "cell_loss" in causes:
            break

    assert "cell_loss" in causes, (
        "a cell was lost to the tumour's own turnover and its death "
        "event did not say so, so it lands in the 'unknown' bucket of "
        "the death breakdown", causes)


def test_the_loss_factor_is_derived_from_the_models_own_clinical_constant():
    """F = 1 - Tpot/Td, both sides sourced, neither chosen."""
    tpot_days = MEASURED_DIVISION_HOURS["cancer"] / 24.0
    td_days = math.log(2) / CALIBRATED_GROWTH_RATE_PER_DAY
    derived = 1.0 - tpot_days / td_days

    assert CANCER_CELL_LOSS_FACTOR == pytest.approx(derived, abs=0.005), (
        f"the shipped loss factor {CANCER_CELL_LOSS_FACTOR} has drifted "
        f"from its own derivation {derived:.4f} = 1 - {tpot_days:.2f}d / "
        f"{td_days:.2f}d. One of the two constants behind it moved; "
        f"re-derive rather than re-tune.")
    assert 0.0 < CANCER_CELL_LOSS_FACTOR < 1.0


def test_normal_epithelium_carries_no_loss_term():
    """Homeostasis here is a capacity limit, not turnover -- and adding
    turnover on top measurably destroyed the tissue. See the constant."""
    assert NORMAL_CELL_LOSS_FACTOR == 0.0, (
        "normal cells gained a loss term. Division is age- and "
        "capacity-gated while death is memoryless, and at F = 1 that "
        "took 110 deaths against 85 divisions across the tissue -- an "
        "aggregate F of 1.294. If this is now intended, the capacity "
        "gate has to come out at the same time.")


# ── the hazard is a ratio ───────────────────────────────────────────


def test_the_hazard_is_zero_before_the_tumour_has_divided():
    """F is deaths per division. Before any division it is undefined,
    and a tumour cannot have lost a share of what it has not made."""
    from cognisom.modules.cellular_module import CellularModule
    mod = CellularModule(config={})
    cell = type("C", (), {"cell_type": "cancer"})()

    mod.cancer_divisions = 0
    mod.cancer_cell_hours = 100.0
    assert mod._cell_loss_hazard(cell) == 0.0

    mod.cancer_divisions = 10
    mod.cancer_cell_hours = 0.0
    assert mod._cell_loss_hazard(cell) == 0.0


def test_the_hazard_tracks_the_realized_birth_rate_not_the_clock():
    """Double the realized birth rate, double the hazard -- with the
    division_time untouched, which is the whole point."""
    from cognisom.modules.cellular_module import CellularModule
    mod = CellularModule(config={})
    cell = type("C", (), {"cell_type": "cancer"})()

    # Both rates below the 1/division_time ceiling, so the ceiling is
    # not what is being measured here -- the test below is.
    mod.cancer_divisions, mod.cancer_cell_hours = 10, 1000.0
    slow = mod._cell_loss_hazard(cell)
    mod.cancer_divisions = 20
    fast = mod._cell_loss_hazard(cell)

    assert fast == pytest.approx(2.0 * slow), (
        "the hazard no longer scales with the realized birth rate; if it "
        "has gone back to 1/division_time, the realized F will overshoot "
        "-- measured 0.968 against a designed 0.667")
    assert slow == pytest.approx(CANCER_CELL_LOSS_FACTOR * 0.01)


def test_the_birth_rate_cannot_exceed_one_division_per_division_time():
    """The ratio estimator is bounded above by arithmetic, not by taste.

    A cell cannot divide more often than once per ``division_time``, so
    divisions per cell-hour cannot exceed ``1 / division_time``. The
    estimator exceeds it only when divisions were counted that the
    cell-hours were not -- a caller that divides a cell before the first
    ``update()`` reports one division against ~0 cell-hours. Unbounded,
    that gave a hazard of 67 per hour and killed the daughter inside one
    step (test_division_inheritance, 2026-12-21).
    """
    from cognisom.modules.cellular_module import CellularModule
    mod = CellularModule(config={})
    cell = type("C", (), {"cell_type": "cancer"})()

    mod.cancer_divisions, mod.cancer_cell_hours = 1, 0.01
    ceiling = CANCER_CELL_LOSS_FACTOR / mod.division_time_cancer
    assert mod._cell_loss_hazard(cell) == pytest.approx(ceiling), (
        "an unbounded ratio estimator is not a rate")

    # And the ceiling moves with the division time, rather than being a
    # second number to keep in step with it.
    mod.division_time_cancer = 24.0
    assert mod._cell_loss_hazard(cell) == pytest.approx(
        CANCER_CELL_LOSS_FACTOR / 24.0)


def test_a_loss_factor_outside_zero_to_one_is_refused():
    from cognisom.modules.cellular_module import CellularModule
    with pytest.raises(ValueError, match="between 0 and 1"):
        CellularModule(config={"cancer_cell_loss_factor": 1.4})


# ── the provenance guard ────────────────────────────────────────────


def test_the_published_cell_loss_range_is_recorded_as_derived_not_measured():
    assert "derived" in ZHARINOV_CLF_PROVENANCE
    assert "PSA" in ZHARINOV_CLF_PROVENANCE, (
        "without the PSA caveat this range reads as a volume measurement "
        "and invites a direct comparison with CALIBRATED_GROWTH_RATE_PER_DAY")
    lo, hi = ZHARINOV_CLF_IQR_PERCENT
    assert lo < ZHARINOV_CLF_MEDIAN_PERCENT < hi
    assert (ZHARINOV_CLF_BY_STAGE_PERCENT["local"]
            > ZHARINOV_CLF_BY_STAGE_PERCENT["locally_advanced"]
            > ZHARINOV_CLF_BY_STAGE_PERCENT["metastatic"])
    # The shipped factor sits BELOW the published prostate range, and
    # that is a measure mismatch rather than an error -- recorded so the
    # two are never silently reconciled into one number.
    assert CANCER_CELL_LOSS_FACTOR * 100 < ZHARINOV_LOWEST_STRATUM_CLF_PERCENT


# ── the balance, measured ───────────────────────────────────────────


@pytest.fixture(scope="module")
def untreated():
    # ring, not the section default: the section run exceeds the
    # suite's 120 s per-test timeout. Ring is also the harder case for
    # this mechanism -- it is the crowded 90-cell necklace, so the
    # capacity gate bites hardest there and a hazard scaled by the
    # nominal period overshoots worst.
    return _run("Baseline", 72.0, tissue="ring")


@pytest.fixture(scope="module")
def deprived():
    return _run("Androgen Deprivation", 72.0, tissue="ring")


@pytest.mark.slow
def test_the_realized_loss_factor_is_the_one_asked_for(untreated):
    """THE test. Everything else can pass with the hazard scaled by the
    nominal period; this one cannot."""
    divisions, deaths = _cancer_balance(untreated)
    assert divisions > 50, ("too few divisions to measure a ratio", divisions)

    realized = deaths / divisions
    assert realized == pytest.approx(CANCER_CELL_LOSS_FACTOR, abs=0.08), (
        f"realized F = {deaths}/{divisions} = {realized:.3f} against a "
        f"configured {CANCER_CELL_LOSS_FACTOR}. If this drifted up toward "
        f"1.0 the hazard is being scaled by the nominal division period "
        f"again, which ignores the age, capacity and AR gates.")
    # Measured 2026-12-21: 453/662 = 0.684. Pinned beside the claim.
    assert realized == pytest.approx(0.684, abs=0.08)


@pytest.mark.slow
def test_an_untreated_tumour_still_grows(untreated):
    """Loss must not be so heavy that the untreated arm has no tumour
    left to treat -- that would hide a broken drug behind a dead model."""
    h = untreated.history
    assert h[-1].n_cancer > h[0].n_cancer, (
        "the untreated tumour did not grow", h[0].n_cancer, h[-1].n_cancer)


@pytest.mark.slow
def test_androgen_deprivation_tips_the_balance_into_regression(
        untreated, deprived):
    """The mission's claim, as a mechanism rather than an applied effect.

    Treatment does not kill here. It lengthens the cycle, while turnover
    carries on at the rate the tumour had already established -- so the
    tumour shrinks because it stops replacing what it loses.
    """
    u0, u1 = untreated.history[0].n_cancer, untreated.history[-1].n_cancer
    d0, d1 = deprived.history[0].n_cancer, deprived.history[-1].n_cancer

    assert d1 < d0, (
        "androgen deprivation did not shrink the tumour", d0, d1)
    assert d1 < u1, ("the treated arm is not smaller than the untreated "
                     "arm", d1, u1)

    div_u, _ = _cancer_balance(untreated)
    div_d, _ = _cancer_balance(deprived)
    assert div_d < div_u, (
        "treatment did not slow division, so any shrinkage came from "
        "somewhere other than the proliferation gate", div_d, div_u)


@pytest.mark.slow
def test_the_death_breakdown_still_reconciles(untreated):
    """The new cause must not break the invariant the breakdown rests on."""
    by_cause = untreated.deaths_by_cause()
    total = _cellular(untreated).get_state()["total_deaths"]
    assert sum(by_cause.values()) == total, (by_cause, total)
    assert by_cause.get("cell_loss", 0) > 0
