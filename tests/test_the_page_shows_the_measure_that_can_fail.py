"""The validation page showed the circular half of a pair.

`SU2CValidationSummary` computes TWO biomarker comparisons side by side,
and the difference between them is the whole point:

* `parp_candidates_with_brca / total_brca_patients` -- the share of
  BRCA/ATM/CDK12 patients flagged as PARP candidates. CIRCULAR:
  `parp_candidate` is *defined* as carrying a mutation in those same
  genes plus PALB2 and CHEK2, so the numerator is implied by the
  denominator and the ratio is 100% whatever the pipeline does. The
  dataclass says so in the comment above the field.
* `hrd_true_positive/false_negative/false_positive/true_negative` --
  scored against ground truth read from the MAF's `Hugo_Symbol` and
  `Variant_Classification`, which is independent of every pipeline stage
  being measured. This one can be wrong.

The page rendered the first as **"PARP Candidate Sensitivity"**, with
help text saying the patients were "correctly identified", and did not
show the second at all. So the number on the public surface was the one
that could not fail, and the honest one sat unused in the same object.

This is the HRD shape a second time. It was fixed in
`validation/mad_study.py` on 2026-12-01 and this copy was missed, which
is why the test below checks the PAGE and not just the computation.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE = REPO_ROOT / "cognisom" / "dashboard" / "_pages" / "36_validation_demo.py"
VALIDATOR = (REPO_ROOT / "cognisom" / "validation" / "su2c_file_validator.py")


def _page() -> str:
    return PAGE.read_text(encoding="utf-8")


# ── the circular figure is off the page ──────────────────────────────

def test_the_page_no_longer_publishes_the_circular_ratio():
    text = _page()

    assert "PARP Candidate Sensitivity" not in text
    assert "correctly identified as PARP candidates" not in text


def test_the_page_does_not_read_the_circular_fields_for_a_metric():
    """The fields may still exist -- they are kept for continuity -- but
    the page must not turn them into a percentage."""
    text = _page()

    assert "parp_candidates_with_brca / max(1," not in text
    assert "parp_pct" not in text


# ── the measure that can fail is the one shown ───────────────────────

def test_the_page_publishes_the_maf_backed_confusion_matrix():
    text = _page()

    assert "HRD Sensitivity" in text
    assert "HRD Specificity" in text
    for field in ("hrd_true_positive", "hrd_false_negative",
                  "hrd_false_positive", "hrd_true_negative"):
        assert field in text, field


def test_the_help_text_says_the_truth_is_independent_of_the_pipeline():
    """Without this a reader cannot tell the new figure from the old
    one, which is exactly how the old one survived."""
    text = _page()

    assert "independently of the" in text
    assert "can be wrong" in text


def test_an_empty_confusion_matrix_is_not_rendered_as_zero_percent():
    """TP+FN == 0 means nothing was evaluable, not 0% sensitivity."""
    text = _page()

    assert "not evaluable" in text
    assert 'if (tp + fn) else None' in text
    assert 'if (tn + fp) else None' in text


# ── the circularity is still recorded where the fields live ──────────

def test_the_validator_still_warns_that_the_old_ratio_is_circular():
    """The fields are retained, so the warning has to travel with them
    or someone will publish the number again."""
    source = VALIDATOR.read_text(encoding="utf-8")

    assert "circular" in source.lower()
    assert "100% by construction" in source


def test_the_two_comparisons_are_computed_from_different_places():
    """The property that makes one of them real: the label comes from
    the MAF, the prediction from the parsed profile."""
    source = VALIDATOR.read_text(encoding="utf-8")

    assert "maf_hrd_ground_truth(patient)" in source
    assert "predicted_hrd = result.parp_candidate" in source


# ── the aggregates beside it are labelled as aggregates ──────────────

def test_a_cohort_mean_is_not_called_an_accuracy():
    """`abs(mean_pred - mean_actual)/mean_actual` compares two MEANS. Two
    cohorts can share a mean while every patient in them is wrong, so
    this cannot be called TMB Accuracy."""
    text = _page()

    assert "TMB Accuracy" not in text
    assert "TMB Cohort-Mean Agreement" in text
    # Phrased to sit inside ONE string literal: the source wraps these
    # help strings across lines, so a phrase spanning two literals is
    # absent from the file text even though it renders fine.
    assert "per-patient accuracy" in text
    assert "COHORT MEANS" in text


def test_a_prevalence_is_not_presented_as_a_score():
    """AR mutations among AR-treated patients is a rate of occurrence --
    there is no truth it is being scored against."""
    text = _page()

    assert "A prevalence, not an accuracy" in text
