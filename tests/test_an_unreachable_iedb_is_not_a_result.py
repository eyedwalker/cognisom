"""An unreachable IEDB must not read as a validated predictor.

`IEDBValidator.query_iedb` wrapped its HTTP call in `except Exception` and
returned `50000.0, 50.0` on any failure, with the comment "Default:
non-binder". Nothing downstream could tell that apart from a measurement,
so with IEDB unreachable every peptide became an observed non-binder: the
reference side of the comparison collapsed to a constant.

The consequence, on the public validation page, was Concordance 100% and
Specificity 100% for a predictor that had called all fifteen
experimentally validated binders in the panel non-binders -- with zero
network contact. A 20-cell block sat under a heatmap axis labelled "Actual
Non-binder", and Sensitivity showed 0% from `TP / max(1, TP + FN)` with
TP and FN both zero, an undefined ratio printed as a score.

Two further things this pins:

- The panel's `expected` field -- "strong", "weak" or "non", the
  experimental label on each entry -- was set on every result row and read
  by no metric at all, while the module docstring advertised "sensitivity
  for known strong binders". That figure now exists, and because it needs
  no network it is reported even when IEDB is silent.

- Agreement with IEDB is agreement with NetMHCpan, which is a model. It is
  not a ground truth, and the axis labels and headings now say so.

These tests stub the HTTP session, so nothing here touches the network.
"""
import pytest

from cognisom.validation.iedb_validator import (
    IEDBValidator,
    IEDBValidationSummary,
    VALIDATION_EPITOPES,
)


class _DeadSession:
    """Every IEDB call raises, as it would with the host unreachable."""

    def post(self, *args, **kwargs):
        raise OSError("Name or service not known")


class _EmptySession:
    """IEDB answers, but with nothing parseable -- a 200 and no rows."""

    class _Resp:
        status_code = 200
        text = ""

    def post(self, *args, **kwargs):
        return self._Resp()


class _ErrorSession:
    class _Resp:
        status_code = 503
        text = "upstream unavailable"

    def post(self, *args, **kwargs):
        return self._Resp()


@pytest.fixture
def validator():
    return IEDBValidator()


# ── a failed query is not a non-binder ──────────────────────────────

@pytest.mark.parametrize(
    "session", [_DeadSession(), _EmptySession(), _ErrorSession()],
    ids=["unreachable", "empty-200", "503"],
)
def test_a_failed_query_returns_none_rather_than_fifty_thousand(validator, session):
    validator.session = session

    assert validator.query_iedb("SLYNTVATL", "HLA-A*02:01") is None


def test_the_old_default_would_have_classified_as_a_non_binder(validator):
    """Why None matters: 50000 nM is a confident non-binder call, and that
    is what the failure path used to return."""
    assert validator.classify(50000.0) not in ("strong", "weak")


# ── the summary refuses to report agreement it does not have ────────

def _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50):
    """Run the panel with IEDB down and a fixed Cognisom prediction."""
    validator.session = _DeadSession()
    monkeypatch.setattr(validator, "predict_cognisom",
                        lambda peptide, allele: cognisom_ic50)
    monkeypatch.setattr("cognisom.validation.iedb_validator.time.sleep",
                        lambda _seconds: None)
    return validator.run_validation()


def test_a_blind_predictor_no_longer_scores_perfect_concordance(
        validator, monkeypatch):
    """The exact old failure: IEDB down, every peptide called a non-binder.

    This used to report concordance 100% and specificity 100%.
    """
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=50000.0)

    assert summary.n_iedb_unavailable == len(VALIDATION_EPITOPES)
    assert summary.n_iedb_compared == 0
    assert summary.iedb_comparison_possible is False

    assert summary.concordance_rate is None
    assert summary.sensitivity is None
    assert summary.specificity is None
    assert summary.correlation is None

    exported = summary.to_dict()
    assert exported["concordance_rate"] is None
    assert exported["specificity"] is None
    assert exported["n_iedb_unavailable"] == len(VALIDATION_EPITOPES)


def test_no_peptide_is_counted_in_the_iedb_confusion_matrix(validator, monkeypatch):
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=50000.0)

    cells = (summary.true_positive, summary.false_positive,
             summary.true_negative, summary.false_negative)
    assert cells == (0, 0, 0, 0)


def test_every_row_is_marked_unavailable_rather_than_scored(validator, monkeypatch):
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=50000.0)

    assert all(r.iedb_available is False for r in summary.results)
    assert {r.iedb_class for r in summary.results} == {"unavailable"}
    assert not any(r.concordant for r in summary.results)


# ── and the experimental comparison still happens ───────────────────

def test_a_blind_predictor_fails_against_the_experimental_labels(
        validator, monkeypatch):
    """The figure that catches it. Calling everything a non-binder misses
    every validated binder, and that is reportable with IEDB down."""
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=50000.0)

    expected_binders = sum(
        1 for _p, _a, expected, _s in VALIDATION_EPITOPES
        if expected in ("strong", "weak"))

    assert summary.sensitivity_vs_experiment == 0.0
    assert summary.exp_false_negative == expected_binders
    assert summary.exp_true_positive == 0
    # It gets the negative controls right by accident, which is exactly
    # why specificity alone must not be quoted as validation.
    assert summary.specificity_vs_experiment == 1.0


def test_a_predictor_that_calls_everything_a_binder_loses_specificity(
        validator, monkeypatch):
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=1.0)

    expected_nonbinders = sum(
        1 for _p, _a, expected, _s in VALIDATION_EPITOPES if expected == "non")

    assert summary.sensitivity_vs_experiment == 1.0
    assert summary.specificity_vs_experiment == 0.0
    assert summary.exp_false_positive == expected_nonbinders


def test_the_experimental_figures_are_reported_even_with_iedb_down(
        validator, monkeypatch):
    """They need no network, so silence from IEDB must not suppress them."""
    summary = _run_with_dead_iedb(validator, monkeypatch, cognisom_ic50=50000.0)
    exported = summary.to_dict()

    assert exported["sensitivity_vs_experiment"] is not None
    assert exported["specificity_vs_experiment"] is not None


def test_the_panel_carries_both_binders_and_negative_controls():
    """A sensitivity/specificity pair needs both, and the panel's labels
    are the only experimental ground truth in this module."""
    labels = [expected for _p, _a, expected, _s in VALIDATION_EPITOPES]

    assert labels.count("non") >= 3, "negative controls"
    assert sum(1 for x in labels if x in ("strong", "weak")) >= 10

    # Pinned exactly because the module docstring and the validation page
    # both quote it in words ("all fifteen", "15 validated binders"). The
    # prose said fourteen while the panel held fifteen; adding an epitope
    # must fail here so the prose is corrected with it.
    assert len(VALIDATION_EPITOPES) == 20
    assert sum(1 for x in labels if x in ("strong", "weak")) == 15


# ── an empty summary does not read as a score ───────────────────────

def test_a_summary_with_no_data_reports_none_not_zero():
    """`TP / max(1, TP + FN)` returned 0.0 for an empty matrix, which the
    page rendered as 0%, a measurement nobody took."""
    summary = IEDBValidationSummary()

    assert summary.sensitivity is None
    assert summary.specificity is None
    assert summary.concordance_rate is None
    assert summary.iedb_comparison_possible is False
