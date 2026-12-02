"""The fallback scored every allele with one allele's motif.

`_predict_pwm_fallback` is what runs when MHCflurry is absent, which on
this project's dev machine happens silently -- ``./venv`` is python 3.13
and falls back here. Three faults, all now surfaced rather than removed,
because inventing per-allele matrices is not something that function can
do honestly.

1. THE ALLELE WAS NEVER READ. The anchors are HLA-A*02:01's (P2 preferring
   L/M/I/V/A, C-terminus preferring L/V/I) and were applied to whatever
   allele was passed, while that allele was copied into ``hla_allele``. A
   prediction for HLA-B*07:02 -- whose real motif prefers proline at P2 --
   came back scored by A*02:01's rules and labelled B*07:02. In a pipeline
   whose entire claim is the patient's own HLA type, that is the one thing
   it must not do quietly. It now reports ``motif_allele`` and warns once
   per allele it cannot model.

2. IT FABRICATED THE TWO RANKING FIELDS. ``percentile_rank`` was
   ``min(100, ic50 / 500 * 50)`` -- a rescaled IC50 wearing a percentile's
   name -- and ``presentation_score`` was ``max(0, 1.0 - ic50 / 50000)``,
   normalised by the 50,000 nM clamp while the motif's reachable range
   tops out at 5,000, so every peptide scored between 0.900 and 0.999.
   ``neoantigen_predictor`` ranks by ``presentation_score`` if and only if
   EVERY candidate has one, so filling these in flipped the ranking key to
   a six-valued pseudo-score and, in a list mixing both scorers, floated
   fallback rows above genuine MHCflurry predictions. Both are None now,
   which is what that module's own docstring already said this path
   returns.

3. IT CANNOT CALL A STRONG BINDER. The score is a sum of three fixed
   bonuses, so affinity takes six values and bottoms out at 52.84 nM --
   above the 50 nM threshold. A PWM run reports zero strong binders
   whatever the peptides are.

No network and no MHCflurry: these call the fallback directly.
"""
from __future__ import annotations

import random

import pytest

from cognisom.genomics.mhcflurry_binding import (
    PWM_FLOOR_NM,
    PWM_MAX_SCORE,
    PWM_MOTIF_ALLELE,
    _PWM_ALLELE_WARNED,
    _predict_pwm_fallback,
)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


# ── 1. the allele it used is on the record ───────────────────────────

@pytest.mark.parametrize("allele", [
    "HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01", "HLA-A*24:02",
])
def test_every_result_names_the_motif_that_scored_it(allele):
    result = _predict_pwm_fallback("NLVPMVATV", allele)

    assert result.hla_allele == allele
    assert result.motif_allele == PWM_MOTIF_ALLELE


def test_the_score_is_the_same_whatever_allele_is_asked_for():
    """The defect, pinned as a property rather than hidden. If someone
    ever makes this scorer allele-aware, this test should fail and be
    deleted -- that is the point."""
    scores = {
        allele: _predict_pwm_fallback("NLVPMVATV", allele).affinity_nm
        for allele in ("HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01")
    }

    assert len(set(scores.values())) == 1, scores


def test_a_reader_can_tell_an_agnostic_prediction_from_a_specific_one():
    """`hla_allele != motif_allele` is the signal, and it is the only
    thing that distinguishes the two cases in the output."""
    specific = _predict_pwm_fallback("NLVPMVATV", PWM_MOTIF_ALLELE)
    agnostic = _predict_pwm_fallback("NLVPMVATV", "HLA-B*07:02")

    assert specific.hla_allele == specific.motif_allele
    assert agnostic.hla_allele != agnostic.motif_allele


def test_an_unmodellable_allele_is_warned_about_once(caplog):
    _PWM_ALLELE_WARNED.discard("B*15:01")
    with caplog.at_level("WARNING"):
        for _ in range(5):
            _predict_pwm_fallback("NLVPMVATV", "HLA-B*15:01")

    warnings = [r for r in caplog.records if "B*15:01" in r.getMessage()]
    assert len(warnings) == 1, "a 20,000-peptide run must not log 20,000 times"
    assert "NOT specific to the requested allele" in warnings[0].getMessage()


def test_the_motif_allele_itself_is_not_warned_about():
    _PWM_ALLELE_WARNED.discard(PWM_MOTIF_ALLELE.replace("HLA-", ""))
    result = _predict_pwm_fallback("NLVPMVATV", PWM_MOTIF_ALLELE)

    assert result.motif_allele == PWM_MOTIF_ALLELE
    assert PWM_MOTIF_ALLELE.replace("HLA-", "") not in _PWM_ALLELE_WARNED


# ── 2. the two ranking fields are absent, not approximate ────────────

def test_the_fallback_reports_no_percentile_and_no_presentation_score():
    result = _predict_pwm_fallback("NLVPMVATV", "HLA-A*02:01")

    assert result.percentile_rank is None
    assert result.presentation_score is None
    assert result.processing_score is None


def test_the_old_presentation_score_put_a_non_binder_near_the_top():
    """Reconstructed, so the fix has teeth. Normalising by the 50,000 nM
    clamp while the reachable maximum is 5,000 compressed every peptide
    into the top tenth of the range."""
    def old_presentation(ic50):
        return max(0, 1.0 - ic50 / 50000)

    worst_possible = old_presentation(5000.0)     # the weakest the motif gives
    best_possible = old_presentation(PWM_FLOOR_NM)

    assert worst_possible == pytest.approx(0.900, abs=1e-3)
    assert best_possible == pytest.approx(0.9989, abs=1e-3)
    assert worst_possible > 0.5, (
        "a 5000 nM non-binder scored above the midpoint, so it outranked "
        "genuine MHCflurry predictions whenever the two were mixed")


def test_a_dict_export_survives_the_absent_fields():
    exported = _predict_pwm_fallback("NLVPMVATV", "HLA-B*07:02").to_dict()

    assert exported["percentile_rank"] is None
    assert exported["presentation_score"] is None
    assert exported["motif_allele"] == PWM_MOTIF_ALLELE
    assert exported["method"] == "pwm_fallback"


# ── 3. six values, and no strong binder among them ───────────────────

def test_the_affinity_takes_only_six_values():
    random.seed(1)
    values = set()
    for _ in range(4000):
        peptide = "".join(random.choice(AMINO_ACIDS) for _ in range(9))
        values.add(round(_predict_pwm_fallback(peptide, "HLA-A*02:01")
                         .affinity_nm, 2))

    assert len(values) == 6, sorted(values)
    assert min(values) == pytest.approx(PWM_FLOOR_NM, abs=0.01)


def test_the_floor_is_derived_from_the_scorer_not_retyped():
    """A hardcoded copy of this number was already wrong by 0.01 the
    first time it was written down."""
    assert PWM_MAX_SCORE == pytest.approx(6.5)
    assert PWM_FLOOR_NM == pytest.approx(52.84, abs=0.01)


def test_the_fallback_can_never_report_a_strong_binder():
    """Pinned so that a count of zero strong binders on a PWM run is read
    as a property of the scorer and not as a result about the peptides."""
    assert PWM_FLOOR_NM > 50.0

    random.seed(7)
    for _ in range(2000):
        peptide = "".join(random.choice(AMINO_ACIDS) for _ in range(9))
        assert _predict_pwm_fallback(peptide, "HLA-A*02:01") \
            .is_strong_binder is False


def test_the_fallback_can_still_tell_binders_from_non_binders():
    """The fix must not flatten what little signal the motif has."""
    good = _predict_pwm_fallback("NLVPMVATV", "HLA-A*02:01")   # L at P2, V at P9
    bad = _predict_pwm_fallback("RRKRRKRRK", "HLA-A*02:01")

    assert good.affinity_nm < bad.affinity_nm
    assert good.is_weak_binder and not bad.is_weak_binder


# ── the retired claim is not repeated ────────────────────────────────

def test_the_docstring_does_not_repeat_the_unreproducible_concordance():
    """"75% IEDB concordance" is not reproducible anywhere in this repo.
    mad/agents.py dropped it as "a fixed string, not a measurement", and
    it came off the validation page on 2026-12-02. This function was its
    origin."""
    doc = _predict_pwm_fallback.__doc__ or ""

    # Assert the CLAIM is gone, not the digits. The docstring still
    # discusses the figure in order to retract it, and a bare
    # `"75%" not in doc` cannot tell a claim from its retraction -- it
    # fired on the retraction itself when first written.
    assert "Less accurate (~75% IEDB concordance)" not in doc
    assert "not reproducible" in doc
    assert "It is not repeated here." in doc
