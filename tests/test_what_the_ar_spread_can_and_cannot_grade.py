"""What spreading AR drive reaches, and what it provably cannot.

THIS FILE USED TO CLOSE A CALIBRATION GAP THAT NO LONGER EXISTS, and
the reason is worth keeping because it is a trap anyone re-deriving the
AR coupling will walk into.

While the division gate read ABSOLUTE AR signalling, spreading drive
around 1.0 could only ever slow cells -- the gate is one-sided, so
E[g] <= 1 for any spread -- and an untreated population lost 11% of its
rate for nothing but having been born varied. `base_division_hours`
corrected for that by shortening the base interval by E[g], derived
from Meyer 1982's labelling index (LI = Ts.E[g]/T0, so the period the
method reports is the HARMONIC mean of the clones' intervals).

The correction was arithmetically right and physically wrong, because
it applied to arms that were never slowed. An AR F877L cell under
enzalutamide sits at 3.05x drive, above the band for every plausible
multiplier (the test below measures 19,997 of 20,000), so it took the
shortened interval with none of the slowdown it was paying for. The
measured result was the resistant arm outgrowing vehicle by 33% -- 256
cells against 192 at 48 h -- which contradicts Balbas 2013, the paper
the 3.05 is sourced to.

So the gate was rekeyed onto SUPPRESSION, which divides each cell's own
drive out, and `base_division_hours` was deleted along with the gap it
closed. The spread now reaches absolute signalling, PSA and the
resistance readouts, and does not reach proliferation at all.

What survives here is the part that was never about the correction: the
analytic E[g] against the drives the engine really assigns, and the
measurement of why an agonist-driven subclone cannot be graded.
"""
from __future__ import annotations

import pytest

from cognisom.modules.cellular_module import (
    AR_DRIVE_SIGMA_SOURCED,
    AR_INTACT_ABOVE,
    ar_drive_from_id,
    ar_drive_rate_correction,
)

SIGMA = AR_DRIVE_SIGMA_SOURCED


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


# ── the diagnostic against the drives the engine really assigns ──────

@pytest.mark.parametrize("n_cells", [1000, 5000, 20000])
def test_the_formula_matches_the_ids_the_engine_assigns(n_cells):
    """The formula assumes drive is lognormal. `ar_drive_from_id` runs
    splitmix64 over the ids 1..N, which is finite and deterministic, so
    the assumption is checkable and is checked here."""
    realised = realised_rate_multiplier(n_cells)

    assert realised == pytest.approx(ar_drive_rate_correction(SIGMA),
                                     rel=0.01)


def test_a_very_small_tumour_departs_from_the_lognormal():
    """Recorded because a reader may rely on the diagnostic: at 100
    cells the id set is too small for the lognormal and E[g] comes out
    high. Direction only -- pinning the magnitude would just churn."""
    small = realised_rate_multiplier(100)
    big = realised_rate_multiplier(20000)

    assert small > big
    assert small > ar_drive_rate_correction(SIGMA) * 1.01


def test_the_spread_can_only_ever_lower_the_mean_rate():
    """E[g] <= 1 for any spread, with equality only at sigma 0. This is
    what made absolute-signalling keying untenable rather than merely
    uncalibrated: there is no spread for which it costs nothing, so a
    correction was always going to be needed, and any correction was
    always going to over-reward the arms sitting above the band."""
    assert ar_drive_rate_correction(0.0) == 1.0
    for sigma in (0.05, 0.2, SIGMA, 0.5, 1.0):
        assert ar_drive_rate_correction(sigma) < 1.0, sigma


# ── what the spread cannot do, and why the gate was rekeyed ──────────

def test_the_spread_cannot_grade_an_agonist_driven_subclone():
    """AR F877L turns enzalutamide into an agonist and puts a cell at
    3.05. A one-sided gate gives every cell above AR_INTACT_ABOVE the
    same interval however high its drive, and 3.05 times any plausible
    multiplier is still above it.

    THIS MEASUREMENT IS THE REASON DIVISION READS SUPPRESSION. Under
    absolute signalling it meant the resistant arm alone could not be
    slowed while 44% of untreated founders could, so the resistant arm
    had to outgrow vehicle -- which Balbas 2013 measured as equivalent.
    No band value fixes it: lowering the band shrinks the untreated
    slowdown but never reaches this subclone either way.
    """
    graded = sum(1 for cid in range(1, 20001)
                 if 3.05 * ar_drive_from_id(cid, SIGMA) < AR_INTACT_ABOVE)

    assert graded <= 3, f"{graded} of 20000 carriers graded"


def test_the_drive_the_gate_would_have_graded_is_real_and_large():
    """The complement of the test above, and the size of what was at
    stake. Untreated founders really do reach far below the band, which
    is what absolute-signalling keying was slowing. That they are no
    longer slowed is a claim about SUPPRESSION on live cells, so it is
    tested on real runs in test_cells_can_differ_in_their_ar_drive
    (`test_an_untreated_run_has_no_withdrawal_deaths_despite_low_drive`
    and `test_suppression_equals_signalling_while_every_cell_is_median`)
    rather than asserted against a constant here.
    """
    drives = [ar_drive_from_id(cid, SIGMA) for cid in range(1, 20001)]
    below = [d for d in drives if d < AR_INTACT_ABOVE]

    assert min(drives) < 0.45, min(drives)
    assert 0.40 < len(below) / len(drives) < 0.48, len(below) / len(drives)
