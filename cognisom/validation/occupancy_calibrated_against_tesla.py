"""Phase 3: what the TESLA table can and cannot say about occupancy.

``affinity_changes_the_outcome`` ends by naming this as the external test
that could discipline the occupancy magnitude, and ``immune_module``
said how: "Score the ranking against it, then set this from data instead
of choice."

**THAT RECIPE CANNOT WORK, AND THE REASON IS ALGEBRAIC.** Occupancy is

    occupancy(x; p) = min(1, (p + ref) / (p + x))        ref = 50 nM

For x > ref this is strictly decreasing in x for every p > 0; for
x <= ref it is 1.0 for every p. So *every* value of p induces the *same*
ordering of peptides, hence the same AUROC, the same AUPRC and the same
top-k. Measured, on MHCflurry's own affinities for the 608 TESLA
peptides: AUROC is **0.7302503905 at p = 0.01 nM and at p = 1,000,000 nM
and at every value between** -- identical to ten decimal places over
eight orders of magnitude. A ranking metric cannot see this parameter.
Scoring the ranking would have produced a number and licensed nothing.

This is the shape of
``project-guards-that-cannot-fail``: a check whose
best possible outcome is unrelated to the thing being checked.

WHAT THE DATA CAN CONSTRAIN is the magnitude, through the observed
recognition RATE rather than the order. Fitting

    P(recognised | x) = k * occupancy(x; p)

by binomial maximum likelihood over the 0/1 validation labels, profiling
over p and letting k absorb everything else recognition needs (a cognate
TCR in the repertoire, the clone present, the assay detecting it):

  * the affinity dependence is **confirmed**, 2dlogL = 21.04 on 1 df
    against a constant-rate null -- which is exactly the null the engine
    implements when the flag is off, so this is a test of the flag
    itself, not of a detail inside it;
  * p is bounded **above** at 100 nM (95% profile likelihood) and is
    **not bounded below**: the maximum sits at the floor of the search,
    so the data prefer the steepest falloff this one-parameter family
    allows;
  * the shipped 50 nM lies **inside** that interval.

So the magnitude stops being a free choice and becomes a bounded one.
That is less than a point estimate and more than the bare ESTIMATE it
replaced, and the distinction is the result.

TWO THINGS THIS DOES NOT DO.

1. It does not make occupancy a better *ranker*. The transform LOSES
   0.0244 AUROC against the raw affinity it is computed from (0.7303 vs
   0.7547), because normalising to the strong-binder cut ties every
   binder at or below 50 nM. Occupancy earns its place as a magnitude
   on the kill signal, not as a score to sort candidates by -- do not
   substitute it into the ranking path.
2. It does not license turning the flag on by default. That is a
   separate decision with its own blast radius.

PROVENANCE. Wells et al., Cell 2020;183:818-834 (PMID 33038342), Table
S4. The table is not open access and is not redistributed here: these
are aggregate statistics derived from it, which is citation. Re-derive
with ``scripts/tesla_benchmark/occupancy_calibration.py`` after
``fetch.sh``; it refuses to run on the PWM fallback.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

#: Wells et al., Cell 2020;183:818-834, PMID 33038342, Table S4.
TESLA_SOURCE = (
    "Wells et al., Cell 2020;183:818-834 (PMID 33038342), Table S4: "
    "608 peptide-HLA pairs across 6 patients with measured binding "
    "affinity and measured T-cell recognition"
)

#: Peptides scored, and how many T cells recognised.
N_PEPTIDES = 608
N_VALIDATED = 37

# ---------------------------------------------------------------------
# Part 1 -- the parameter is invisible to any ranking metric
# ---------------------------------------------------------------------

#: AUROC of occupancy as a score, on MHCflurry affinity. One number,
#: because every p in P_GRID_SPAN_NM gives exactly this.
AUROC_OCCUPANCY_ANY_P = 0.7302503905

#: The span over which that was checked, in nM.
P_GRID_SPAN_NM: Tuple[float, float] = (0.01, 1e6)

#: AUROC of the raw affinity the occupancy is computed from.
AUROC_RAW_AFFINITY = 0.7546741137

#: Occupancy is a strictly monotone function of affinity for every p,
#: so this is not an empirical coincidence; the measurement confirms the
#: algebra rather than discovering it.
RANKING_IS_INVARIANT_IN_P = True


def auroc_lost_by_the_transform() -> float:
    """How much AUROC normalising to the strong-binder cut costs."""
    return AUROC_RAW_AFFINITY - AUROC_OCCUPANCY_ANY_P


# ---------------------------------------------------------------------
# Part 2 -- the magnitude, by profile likelihood
# ---------------------------------------------------------------------

#: 2*(logL - logL_null) for the occupancy model against a constant
#: recognition rate, on MHCflurry affinity. 1 df; chi2 is 3.84 at
#: alpha=0.05 and 10.83 at alpha=0.001.
LIKELIHOOD_RATIO_2DLOGL = 21.044

#: Degrees of freedom of that test.
LRT_DF = 1

#: 95% profile-likelihood interval for the effective peptide
#: concentration, in nM. The lower end is the floor of the search grid,
#: NOT a bound: the likelihood is still rising there.
CONCENTRATION_INTERVAL_NM: Tuple[float, float] = (0.01, 100.0)

#: True when the maximum sat on the grid floor, i.e. the data do not
#: bound the parameter from below.
MLE_AT_SEARCH_FLOOR = True

#: The nuisance parameter at the maximum: recognition probability for a
#: peptide at full occupancy. Not a result -- it absorbs repertoire and
#: assay effects this model does not separate.
K_AT_MLE = 0.0985

#: Observed recognition rate by MHCflurry-affinity bin:
#: (low nM, high nM or None for open-ended, n, validated, rate).
RECOGNITION_BY_AFFINITY: Tuple[Tuple[float, Optional[float], int, int,
                                     float], ...] = (
    (10.0, 50.0, 237, 29, 0.122),
    (50.0, 100.0, 136, 5, 0.037),
    (100.0, 500.0, 118, 2, 0.017),
    (500.0, 1000.0, 36, 0, 0.000),
    (1000.0, 5000.0, 43, 1, 0.023),
    (5000.0, None, 38, 0, 0.000),
)


def shipped_value_is_inside(value_nm: float) -> bool:
    """Is a candidate concentration consistent with the TESLA labels?"""
    lo, hi = CONCENTRATION_INTERVAL_NM
    return lo <= float(value_nm) <= hi


def direction_is_confirmed(alpha: str = "0.001") -> bool:
    """Does the affinity dependence beat a constant rate?"""
    critical = {"0.05": 3.841, "0.01": 6.635, "0.001": 10.828}[alpha]
    return LIKELIHOOD_RATIO_2DLOGL > critical


def verdict() -> Dict[str, object]:
    """What Phase 3 settled, for the methods page and the tests."""
    from cognisom.engine.py.immune.mhc_loading import (
        PEPTIDE_CONCENTRATION_NM)
    return {
        "source": TESLA_SOURCE,
        "n_peptides": N_PEPTIDES,
        "n_validated": N_VALIDATED,
        "ranking_can_calibrate_this": not RANKING_IS_INVARIANT_IN_P,
        "auroc_identical_across_p": AUROC_OCCUPANCY_ANY_P,
        "auroc_lost_vs_raw_affinity": round(
            auroc_lost_by_the_transform(), 4),
        "direction_confirmed": direction_is_confirmed("0.001"),
        "likelihood_ratio_2dlogL": LIKELIHOOD_RATIO_2DLOGL,
        "concentration_interval_nm": CONCENTRATION_INTERVAL_NM,
        "bounded_below": not MLE_AT_SEARCH_FLOOR,
        "shipped_nm": PEPTIDE_CONCENTRATION_NM,
        "shipped_is_consistent": shipped_value_is_inside(
            PEPTIDE_CONCENTRATION_NM),
        "still_not_a_point_estimate": True,
    }


def describe() -> str:
    """One paragraph, for a methods row."""
    lo, hi = CONCENTRATION_INTERVAL_NM
    return (
        f"Peptide occupancy was tested against {N_PEPTIDES} TESLA "
        f"peptide-HLA pairs with measured T-cell recognition "
        f"({N_VALIDATED} recognised). The affinity dependence is "
        f"confirmed against a constant-rate null "
        f"(2dlogL = {LIKELIHOOD_RATIO_2DLOGL:.1f}, {LRT_DF} df). The "
        f"effective peptide concentration is bounded above at {hi:.0f} "
        f"nM (95% profile likelihood) and is not bounded below, so it "
        f"remains a bounded choice rather than a fitted value. A "
        f"ranking metric cannot calibrate it at all: occupancy is "
        f"monotone in affinity, so AUROC is "
        f"{AUROC_OCCUPANCY_ANY_P:.4f} for every concentration from "
        f"{lo} to {P_GRID_SPAN_NM[1]:.0e} nM."
    )
