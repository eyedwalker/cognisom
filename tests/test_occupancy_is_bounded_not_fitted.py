"""What the TESLA labels did and did not settle about peptide occupancy.

The headline is a negative result, and it is the part worth guarding:
**a ranking metric cannot calibrate the occupancy concentration.** The
repository told itself twice to "score the ranking against TESLA, then
set this from data". Doing that would have produced a number and
licensed nothing, because occupancy is a monotone function of affinity
for every concentration, so AUROC is literally identical across eight
orders of magnitude.

So the first test here re-derives that invariance from the shipped
function rather than trusting the note about it. If someone widens the
occupancy model -- a second parameter, a Hill exponent, an affinity
floor -- the invariance may genuinely break, and then this test fails
and the comment in ``mhc_loading`` needs rewriting rather than
believing. That is the intended behaviour: it is pinned as a property
of the current functional form, not as a law.

What the labels DID settle is recorded in
``validation/occupancy_calibrated_against_tesla``: the direction is
confirmed against a constant-rate null, and the magnitude is bounded
above. The tests below hold the shipped value under that bound and hold
the claims to what the evidence supports -- in particular that this is
NOT a point estimate and NOT a licence to enable the flag.
"""
from __future__ import annotations

import pytest

from cognisom.engine.py.immune.mhc_loading import (
    OCCUPANCY_REFERENCE_IC50_NM,
    OCCUPANCY_SOURCE,
    OCCUPANCY_STATUS,
    PEPTIDE_CONCENTRATION_MAX_NM,
    PEPTIDE_CONCENTRATION_NM,
    occupancy_from_ic50,
    occupancy_report,
)
from cognisom.validation import occupancy_calibrated_against_tesla as cal


# ---------------------------------------------------------------------
# the negative result, re-derived
# ---------------------------------------------------------------------

#: Eight orders of magnitude, spanning and exceeding the profile
#: interval. Deliberately includes values the data exclude: the point
#: is that ranking cannot tell them apart, excluded or not.
CONCENTRATIONS_NM = (0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 1e3, 1e4, 1e6)

#: Affinities spanning strong binders, the cut itself, and non-binders.
AFFINITIES_NM = (0.5, 5.0, 25.0, 49.9, 50.0, 50.1, 120.0, 480.0,
                 1_000.0, 12_000.0)


def _ranking(concentration_nm):
    """Peptide indices ordered by occupancy, ties broken by affinity."""
    scored = [
        (occupancy_from_ic50(
            x, peptide_concentration_nm=concentration_nm), i)
        for i, x in enumerate(AFFINITIES_NM)
    ]
    return [i for _, i in sorted(scored)]


def test_every_concentration_gives_the_same_ranking():
    """The algebraic fact, measured on the shipped function.

    occupancy = min(1, (p + ref) / (p + x)) is strictly decreasing in x
    above the reference and flat at 1.0 below it, for every p. So the
    order never moves, and no rank-based metric -- AUROC, AUPRC, top-k
    -- can distinguish one concentration from another.
    """
    rankings = {p: _ranking(p) for p in CONCENTRATIONS_NM}
    first = rankings[CONCENTRATIONS_NM[0]]
    for p, order in rankings.items():
        assert order == first, (
            f"concentration {p} nM reordered the peptides, so the "
            f"invariance this module documents no longer holds and "
            f"mhc_loading's comment about it must be rewritten")


def test_the_strong_binders_are_tied_whatever_the_concentration():
    """Why the transform loses AUROC: everything at or below the cut
    saturates, so a 1 nM binder and a 50 nM binder are indistinguishable.
    """
    below = [x for x in AFFINITIES_NM if x <= OCCUPANCY_REFERENCE_IC50_NM]
    assert len(below) >= 3, "fixture must contain several strong binders"
    for p in CONCENTRATIONS_NM:
        values = {occupancy_from_ic50(x, peptide_concentration_nm=p)
                  for x in below}
        assert values == {1.0}, (
            f"at {p} nM the strong binders were not all saturated: "
            f"{values}")


def test_the_concentration_does_change_the_magnitude():
    """The parameter is not inert -- it is invisible to RANKING only.

    Without this, the invariance test above would also pass for a
    function that ignored its concentration argument entirely, which is
    a different and much worse bug.
    """
    weak = 1_000.0
    steep = occupancy_from_ic50(weak, peptide_concentration_nm=0.01)
    shallow = occupancy_from_ic50(weak, peptide_concentration_nm=1e6)
    assert steep < shallow, "concentration must move the magnitude"
    assert steep < 0.1, (
        "at a low effective concentration a 1,000 nM binder should be "
        f"strongly attenuated, got {steep}")
    assert shallow > 0.9, (
        "at a high effective concentration attenuation should nearly "
        f"vanish, got {shallow}")


# ---------------------------------------------------------------------
# what the labels did settle
# ---------------------------------------------------------------------

def test_the_direction_beats_a_constant_rate():
    """The null here is exactly what the engine does with the flag off."""
    assert cal.direction_is_confirmed("0.001"), (
        f"2dlogL = {cal.LIKELIHOOD_RATIO_2DLOGL} should clear 10.83")
    assert cal.LRT_DF == 1
    # Pinned beside the claim, loosely: the claim is "clears the 0.001
    # critical value", not "equals 21.044".
    assert cal.LIKELIHOOD_RATIO_2DLOGL == pytest.approx(21.0, abs=1.0)


def test_the_shipped_concentration_is_under_the_measured_bound():
    lo, hi = cal.CONCENTRATION_INTERVAL_NM
    assert PEPTIDE_CONCENTRATION_NM <= PEPTIDE_CONCENTRATION_MAX_NM
    assert PEPTIDE_CONCENTRATION_MAX_NM == hi, (
        "the bound in mhc_loading must be the one the calibration "
        "derived, not a second opinion")
    assert cal.shipped_value_is_inside(PEPTIDE_CONCENTRATION_NM)
    assert not cal.shipped_value_is_inside(hi * 10), (
        "a concentration an order of magnitude above the bound must "
        "read as inconsistent")


def test_the_parameter_is_still_not_a_point_estimate():
    """The honest limit of the result, asserted so it cannot be
    quietly upgraded to 'fitted' in a later edit."""
    assert cal.MLE_AT_SEARCH_FLOOR is True
    assert cal.verdict()["bounded_below"] is False
    assert cal.verdict()["still_not_a_point_estimate"] is True
    assert OCCUPANCY_STATUS == "BOUNDED", (
        "ESTIMATE understates it and MEASURED overstates it")


def test_the_source_says_what_was_confirmed_and_what_was_bounded():
    src = OCCUPANCY_SOURCE.lower()
    assert "33038342" in OCCUPANCY_SOURCE, "the PMID must be present"
    assert "confirmed" in src and "bounded" in src
    assert "estimate" not in src, (
        "the magnitude is no longer a bare estimate; the string should "
        "not still say so")


def test_the_report_carries_the_bound_to_the_methods_page():
    rep = occupancy_report()
    assert rep["status"] == "BOUNDED"
    assert rep["peptide_concentration_max_nm"] == (
        PEPTIDE_CONCENTRATION_MAX_NM)
    assert "ranking" in str(rep["calibration"]).lower(), (
        "the methods page should carry the warning that ranking cannot "
        "calibrate this, since that is the mistake worth preventing")


def test_occupancy_is_not_offered_as_a_better_ranker():
    """It loses AUROC against the affinity it is computed from."""
    assert cal.auroc_lost_by_the_transform() > 0.0, (
        "if the transform ever stops losing AUROC, the advice in "
        "mhc_loading not to rank by it needs revisiting")
    assert cal.AUROC_RAW_AFFINITY > cal.AUROC_OCCUPANCY_ANY_P


def test_the_recognition_rate_falls_with_affinity():
    """The shape the fit rests on, held as a trend rather than a curve.

    Not monotone cell by cell -- one of 43 peptides in the 1,000-5,000
    nM bin was recognised -- so the claim is about the strong-binder bin
    against the rest, which is what the likelihood ratio tests.
    """
    bins = cal.RECOGNITION_BY_AFFINITY
    assert len(bins) >= 4
    strongest = bins[0]
    assert strongest[0] <= 50.0, "first bin should be the strong binders"
    rest_n = sum(b[2] for b in bins[1:])
    rest_v = sum(b[3] for b in bins[1:])
    assert rest_n > 0
    assert strongest[4] > (rest_v / rest_n) * 2.0, (
        "strong binders should be recognised at more than twice the "
        "rate of everything above the cut")
    assert sum(b[2] for b in bins) == cal.N_PEPTIDES
    assert sum(b[3] for b in bins) == cal.N_VALIDATED


def test_the_describe_string_does_not_overclaim():
    """Both halves must be stated: what was confirmed, what was not.

    This first used a forbidden-substring list, which failed on the
    sentence "remains a bounded choice rather than a fitted value" --
    the phrase appears precisely because the text is DENYING it. A
    substring cannot tell a claim from its negation, so assert the
    disclaimers themselves instead.
    """
    text = cal.describe()
    assert "bounded above" in text
    assert "not bounded below" in text
    assert "confirmed" in text
    assert "rather than a fitted value" in text, (
        "the text must say explicitly that this is not a fitted value")
    assert "cannot calibrate it" in text, (
        "the ranking warning belongs in the one-paragraph summary too")
