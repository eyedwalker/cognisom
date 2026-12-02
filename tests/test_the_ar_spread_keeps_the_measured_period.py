"""Spreading AR drive must not quietly change how fast cancer divides.

`ar_drive_rate_correction` records why the obvious fix is wrong: the
gate is one-sided, so spreading drive around 1.0 only ever slows cells,
and scaling every interval by the mean rate multiplier to make the cell
COUNT match overshoots further the longer the run -- 1.05 of the
homogeneous count at 24 h, 1.50 by 72 h. No constant can fix a
compounding mixture, so the spread was left off by default with a stated
calibration gap.

This closes that gap, by calibrating the thing the measurement actually
measures instead of the cell count.

MEASURED_DIVISION_HOURS comes from a thymidine labelling index (Meyer
1982). LI is the share of cells in S phase, so for a mixture
LI = Ts * E[g] / T0 and the period the method reports is T0 / E[g] --
the HARMONIC mean of the clones' intervals. Setting that to the measured
period gives the base interval as period * E[g]. The arithmetic mean
would instead want period / E[1/g], and the two differ by 4% (989 h
against 950 h), which is why the target has to be named rather than
assumed.

The tests below check that choice three ways: the defining relation, the
drives the engine really assigns rather than the lognormal the formula
assumes, and that nothing moves while the spread is off.
"""
from __future__ import annotations

import math

import pytest

from cognisom.modules.cellular_module import (
    AR_DRIVE_SIGMA_SOURCED,
    AR_INTACT_ABOVE,
    MEASURED_DIVISION_HOURS,
    ar_drive_from_id,
    ar_drive_rate_correction,
    base_division_hours,
)

SIGMA = AR_DRIVE_SIGMA_SOURCED
MEASURED_CANCER = MEASURED_DIVISION_HOURS["cancer"]


def realised_rate_multiplier(n_cells: int, sigma: float = SIGMA) -> float:
    """E[g] over the drives the engine assigns to ids 1..n_cells.

    Deliberately NOT the analytic formula: this is the quantity the
    formula is a model of.
    """
    gs = []
    for cell_id in range(1, n_cells + 1):
        drive = ar_drive_from_id(cell_id, sigma)
        gs.append(drive if drive < AR_INTACT_ABOVE else 1.0)
    return sum(gs) / len(gs)


# ── the spread off changes nothing ───────────────────────────────────

@pytest.mark.parametrize("period", [12.0, 90.0, 1111.0, 8333.0])
def test_with_no_spread_the_base_interval_is_the_period(period):
    """The bit-identical guarantee. Every pinned count in the suite was
    measured with sigma 0, and this is what keeps them valid."""
    assert base_division_hours(period, 0.0) == period


def test_a_module_with_no_spread_uses_the_period_it_was_given():
    from cognisom.modules.cellular_module import CellularModule

    mod = CellularModule({"division_time_cancer": MEASURED_CANCER,
                          "division_time_normal": 8333.0})

    assert mod.division_time_cancer == MEASURED_CANCER
    assert mod.division_time_cancer_target == MEASURED_CANCER


# ── the derivation ───────────────────────────────────────────────────

def test_the_base_interval_realises_the_measured_period():
    """The defining property, asserted as a relation rather than a
    number: base / E[g] is the period the LI method would report back."""
    base = base_division_hours(MEASURED_CANCER, SIGMA)
    realised_period = base / ar_drive_rate_correction(SIGMA)

    assert realised_period == pytest.approx(MEASURED_CANCER, rel=1e-12)


def test_the_measured_clock_cancer_interval_comes_out_near_989_hours():
    """The number beside the claim. 1111 h * E[g] 0.8903."""
    base = base_division_hours(MEASURED_CANCER, SIGMA)

    assert base == pytest.approx(989.1, abs=0.5)
    assert base < MEASURED_CANCER, "spread slows cells, so the base is shorter"


def test_naming_the_wrong_mean_would_move_the_answer_four_percent():
    """Why the LI derivation is in the docstring. The arithmetic-mean
    target is a different, defensible-looking number, and wrong here."""
    a = math.log(AR_INTACT_ABOVE) / SIGMA
    from statistics import NormalDist
    nd = NormalDist()
    e_inverse = (math.exp(SIGMA * SIGMA / 2) * nd.cdf(a + SIGMA)
                 + (1 - nd.cdf(a)))
    arithmetic_target = MEASURED_CANCER / e_inverse
    harmonic_target = base_division_hours(MEASURED_CANCER, SIGMA)

    assert arithmetic_target == pytest.approx(950.2, abs=1.0)
    assert harmonic_target - arithmetic_target > 30.0


# ── against the drives the engine really assigns ─────────────────────

@pytest.mark.parametrize("n_cells", [1000, 5000, 20000])
def test_the_formula_matches_the_ids_the_engine_assigns(n_cells):
    """The formula assumes drive is lognormal. `ar_drive_from_id` runs
    splitmix64 over the ids 1..N, which is finite and deterministic, so
    the assumption is checkable and is checked here."""
    realised = realised_rate_multiplier(n_cells)

    assert realised == pytest.approx(ar_drive_rate_correction(SIGMA),
                                     rel=0.01)


@pytest.mark.parametrize("n_cells", [1000, 20000])
def test_a_calibrated_tumour_realises_the_measured_period(n_cells):
    """End to end on the real assignment: the base interval this returns,
    divided by the rate multiplier those cells actually have, is the
    measured period to within a percent."""
    base = base_division_hours(MEASURED_CANCER, SIGMA)

    realised_period = base / realised_rate_multiplier(n_cells)

    assert realised_period == pytest.approx(MEASURED_CANCER, rel=0.01)


def test_a_very_small_tumour_is_not_calibrated_by_this():
    """Recorded because the docstring says so and a reader may rely on
    it: at 100 cells the id set is too small for the lognormal, E[g]
    comes out high and the correction under-corrects. Direction only --
    pinning the magnitude would just churn."""
    small = realised_rate_multiplier(100)
    big = realised_rate_multiplier(20000)

    assert small > big
    assert small > ar_drive_rate_correction(SIGMA) * 1.01


# ── what the spread cannot do ────────────────────────────────────────

def test_the_spread_cannot_grade_an_agonist_driven_subclone():
    """AR F877L turns enzalutamide into an agonist and puts a cell at
    3.05. The gate is one-sided, so every cell above AR_INTACT_ABOVE
    shares one interval however high its drive -- and 3.05 times any
    plausible multiplier is still above it. So turning the spread on
    grades untreated and castrate cells and leaves the resistant
    subclone uniform, which is a limit on what it buys."""
    graded = sum(1 for cid in range(1, 20001)
                 if 3.05 * ar_drive_from_id(cid, SIGMA) < AR_INTACT_ABOVE)

    assert graded <= 3, f"{graded} of 20000 carriers graded"


def test_the_correction_only_ever_shortens_the_base_interval():
    """E[g] <= 1 for any spread, with equality only at sigma 0: under a
    one-sided cap any heterogeneity reduces the population rate, so the
    base interval can never need lengthening."""
    for sigma in (0.0, 0.05, 0.2, SIGMA, 0.5, 1.0):
        assert base_division_hours(1000.0, sigma) <= 1000.0 + 1e-9
