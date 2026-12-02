"""A mean over an empty set, printed as a measurement.

``NeoantigenPredictor.summary`` reported

    "mean_agretopicity": (
        sum(n.agretopicity for n in neoantigens if n.is_weak_binder) /
        max(1, sum(1 for n in neoantigens if n.is_weak_binder))
    )

-- numerator and denominator both restricted to the binders, and the
denominator floored at 1. So a run in which nothing bound divided 0 by 1
and reported ``mean_agretopicity: 0.0``: an average of nothing, in the
shape of a number somebody measured. Varying the agretopicity of every
record across its whole domain (0.0, 0.01, 0.5, 1.0, 3.7, 100, 5000) on
three non-binders moved the output not at all -- it was 0.0 each time, a
property of the arithmetic rather than of the peptides.

IT IS REACHABLE ON REAL INPUT, both ways round. Measured through this
repo's own ``predict``:

* the approximate PWM scorer, one missense in a poly-basic 30-mer on
  HLA-A*02:01 -> 38 records, 0 binders, every record carrying a real
  agretopicity of exactly 1.0, summarised as 0.0;
* mhcflurry-2.0.6, KRAS p.G12D against HLA-B*07:02 -> 38 records, 0
  binders, real agretopicities running 0.147 to 1.621 with a true mean
  of 0.934, summarised as 0.0.

Neither is an exotic input: a patient allele whose groove the mutant
peptides do not fit is the ordinary negative result this pipeline exists
to produce, and it is exactly the case the metric could not express.

0.0 IS NOT A NEUTRAL DEFAULT. In this repository agretopicity is
``wt_affinity / mutant_affinity`` (``neoantigen_predictor`` line 658), so
higher means the mutant binds better than self; 0.0 is the end of the
range that reads "every candidate is bound far worse than the wild
type". The external TESLA feature of the same name is the reciprocal, in
which 0.0 is instead the most interesting value a neoantigen can have.
Which direction the zero flatters therefore depends on which convention
the reader holds, and both readings are false here, because nothing was
averaged.

A fourth fault in the same property: the empty-list early return omitted
``mean_agretopicity``, ``mean_agretopicity_n``, ``best_affinity_nm``,
``non_binders`` and ``alleles_with_binders`` altogether, so
``summary([])["mean_agretopicity"]`` raised KeyError while
``summary([three non-binders])["mean_agretopicity"]`` returned 0.0 -- the
two cases a caller is least able to tell apart, reported in two
incompatible ways.

The mean is now None when nothing bound, and ``mean_agretopicity_n``
carries its own denominator, which is NOT the ``weak_binders`` column:
``is_weak_binder`` is set on strong binders too, while ``weak_binders``
counts only the ones that are weak and not strong.

These tests construct records directly, except the two end-to-end ones,
which force the PWM path -- no network, no MHCflurry, no GPU.
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cognisom.genomics import mhcflurry_binding as mb
from cognisom.genomics.gene_protein_mapper import ProteinInfo
from cognisom.genomics.neoantigen_predictor import Neoantigen, NeoantigenPredictor
from cognisom.genomics.vcf_parser import Variant


def _old_rule(neoantigens):
    """The arithmetic this file removes, reconstructed verbatim."""
    return (
        sum(n.agretopicity for n in neoantigens if n.is_weak_binder) /
        max(1, sum(1 for n in neoantigens if n.is_weak_binder))
    )


def _neo(affinity_nm, agretopicity, peptide="AAAAAAAAC", gene="TP53"):
    """One record, classified the way ``predict`` classifies them."""
    return Neoantigen(
        peptide=peptide,
        wild_type_peptide="AAAAAAAAV",
        source_gene=gene,
        mutation="R248W",
        protein_change="p.R248W",
        mutation_position_in_peptide=0,
        peptide_length=9,
        best_hla_allele="HLA-A*02:01",
        binding_affinity_nm=affinity_nm,
        percentile_rank=50.0,
        # Exactly the predictor's own cuts: < 50 nM strong, < 500 nM weak,
        # and `is_weak_binder` true for strong binders as well.
        is_strong_binder=affinity_nm < 50,
        is_weak_binder=affinity_nm < 500,
        binding_level=("strong" if affinity_nm < 50
                       else "weak" if affinity_nm < 500 else "non-binder"),
        agretopicity=agretopicity,
    )


# Three non-binders, which is the shape of the audit that found this.
NO_BINDERS = [_neo(1200.0, 0.8, "AAAAAAAAC"),
              _neo(4000.0, 1.3, "AAAAAAAAD"),
              _neo(26000.0, 0.4, "AAAAAAAAE")]

# Two binders and a non-binder, with a mean of (1.5 + 3.5) / 2 = 2.5.
A_REAL_MIX = [_neo(120.0, 1.5, "AAAAAAAAC"),
              _neo(300.0, 3.5, "AAAAAAAAD"),
              _neo(4000.0, 9.0, "AAAAAAAAE")]


# ── the headline: nothing bound is not an agretopicity of zero ───────

def test_a_set_with_no_binders_reports_no_mean_at_all():
    assert NeoantigenPredictor.summary(NO_BINDERS)["mean_agretopicity"] is None


def test_the_old_rule_printed_that_as_a_measured_zero():
    """What the number used to be, so the fix has teeth."""
    assert _old_rule(NO_BINDERS) == 0.0


@pytest.mark.parametrize("agretopicity",
                         [0.0, 0.01, 0.5, 1.0, 3.7, 100.0, 5000.0])
def test_the_whole_domain_of_agretopicity_used_to_make_no_difference(
        agretopicity):
    """The audit's probe: vary the input across its range and watch the
    output not move. 0.0 for every one of these under the old rule."""
    records = [_neo(1200.0, agretopicity, "AAAAAAAA" + c) for c in "CDE"]

    assert _old_rule(records) == 0.0

    summary = NeoantigenPredictor.summary(records)
    assert summary["mean_agretopicity"] is None
    assert summary["mean_agretopicity_n"] == 0


def test_the_records_are_really_there_and_really_carry_agretopicity():
    """Guard against the test passing for the wrong reason: these are
    three real records with three distinct real agretopicities, and it is
    only the binder filter that empties the population."""
    summary = NeoantigenPredictor.summary(NO_BINDERS)

    assert summary["total"] == 3
    assert summary["non_binders"] == 3
    assert sorted(n.agretopicity for n in NO_BINDERS) == [0.4, 0.8, 1.3]


# ── and a genuine result is untouched ────────────────────────────────

def test_a_real_binder_set_averages_exactly_as_before():
    """The fix must not move a measured number: same addends, same order,
    bit-identical."""
    summary = NeoantigenPredictor.summary(A_REAL_MIX)

    assert summary["mean_agretopicity"] == 2.5
    assert summary["mean_agretopicity"] == _old_rule(A_REAL_MIX)


def test_one_binder_averages_to_its_own_value():
    """A fixture of one hides a wrong denominator, so this is pinned
    alongside the three-record case rather than instead of it."""
    records = [_neo(200.0, 2.75, "AAAAAAAAC")]

    summary = NeoantigenPredictor.summary(records)
    assert summary["mean_agretopicity"] == 2.75
    assert summary["mean_agretopicity_n"] == 1
    assert summary["mean_agretopicity"] == _old_rule(records)


def test_a_binder_whose_agretopicity_really_is_zero_still_scores_zero():
    """An agretopicity of 0.0 is a measurable outcome -- a mutant that
    binds nothing while its wild type binds well. It must not be confused
    with having measured nothing."""
    records = [_neo(200.0, 0.0, "AAAAAAAAC"), _neo(300.0, 0.0, "AAAAAAAAD")]

    summary = NeoantigenPredictor.summary(records)

    assert summary["mean_agretopicity"] == 0.0
    assert summary["mean_agretopicity_n"] == 2


def test_every_column_of_a_real_summary_is_unchanged():
    """The whole dict, so a second metric cannot move unnoticed."""
    summary = NeoantigenPredictor.summary(A_REAL_MIX)

    assert summary["total"] == 3
    assert summary["strong_binders"] == 0
    assert summary["weak_binders"] == 2
    assert summary["non_binders"] == 1
    assert summary["vaccine_candidates"] == 0
    assert summary["genes_with_neoantigens"] == ["TP53"]
    assert summary["best_affinity_nm"] == 120.0
    assert summary["alleles_with_binders"] == ["HLA-A*02:01"]


# ── the denominator is reported, and it is not the weak_binders column ─

def test_the_mean_says_how_many_records_it_averaged():
    assert NeoantigenPredictor.summary(A_REAL_MIX)["mean_agretopicity_n"] == 2


def test_a_strong_binder_counts_toward_the_mean_but_not_toward_weak():
    """``is_weak_binder`` is true for strong binders, so the mean's
    denominator is ``strong_binders + weak_binders`` and a reader who
    took it to be ``weak_binders`` would divide by the wrong number."""
    records = [_neo(10.0, 4.0, "AAAAAAAAC"),      # strong: < 50 nM
               _neo(300.0, 2.0, "AAAAAAAAD"),     # weak
               _neo(9000.0, 7.0, "AAAAAAAAE")]    # non-binder

    summary = NeoantigenPredictor.summary(records)

    assert summary["strong_binders"] == 1
    assert summary["weak_binders"] == 1, "weak excludes the strong binder"
    assert summary["mean_agretopicity_n"] == 2, "the mean does not"
    assert summary["mean_agretopicity"] == 3.0   # (4.0 + 2.0) / 2


def test_a_set_of_only_strong_binders_is_still_averaged():
    records = [_neo(10.0, 4.0, "AAAAAAAAC"), _neo(20.0, 6.0, "AAAAAAAAD")]

    summary = NeoantigenPredictor.summary(records)

    assert summary["weak_binders"] == 0
    assert summary["mean_agretopicity_n"] == 2
    assert summary["mean_agretopicity"] == 5.0


# ── an empty list answers the same questions, in the same shape ──────

def test_an_empty_list_reports_none_rather_than_raising():
    summary = NeoantigenPredictor.summary([])

    assert summary["mean_agretopicity"] is None
    assert summary["mean_agretopicity_n"] == 0


def test_the_old_empty_branch_raised_on_the_key_it_omitted():
    """The two cases a caller can least tell apart used to be reported in
    two incompatible ways: KeyError for an empty list, 0.0 for a list of
    non-binders."""
    def old_empty_branch():
        return {"total": 0, "strong_binders": 0, "weak_binders": 0,
                "vaccine_candidates": 0, "genes_with_neoantigens": []}

    with pytest.raises(KeyError):
        old_empty_branch()["mean_agretopicity"]

    assert NeoantigenPredictor.summary([])["mean_agretopicity"] is None


def test_the_summary_has_the_same_keys_whether_anything_was_predicted():
    assert set(NeoantigenPredictor.summary([])) == set(
        NeoantigenPredictor.summary(A_REAL_MIX))


def test_an_empty_list_claims_no_best_affinity_either():
    """The minimum of an empty set is not a number. That key existed only
    because the early return kept ``min()`` from raising."""
    summary = NeoantigenPredictor.summary([])

    assert summary["best_affinity_nm"] is None
    assert summary["total"] == 0
    assert summary["non_binders"] == 0
    assert summary["alleles_with_binders"] == []


# ── end to end, through predict(), on both scorers' behaviour ────────

def _poly_basic_run(monkeypatch):
    """One missense in a poly-basic 30-mer, scored by the PWM path.

    R/K-rich peptides fit no modelled groove, so every window comes back
    a non-binder -- the real negative result, produced by the real code
    path, with no network and no MHCflurry.
    """
    monkeypatch.setattr(mb, "is_mhcflurry_available", lambda: False)

    sequence = "RRKRRKRRKRRKRRKRRKRRKRRKRRKRRK"
    protein = ProteinInfo(gene="FAKE1", uniprot_id="X",
                          protein_name="poly-basic test protein",
                          sequence=sequence, length=len(sequence))
    variant = Variant(chrom="chr1", pos=1, id=".", ref="C", alt="T",
                      qual=99.0, filter_status="PASS", gene="FAKE1",
                      protein_change="p.R16K", is_coding=True,
                      is_cancer_driver=True, tumor_af=0.4)

    predictor = NeoantigenPredictor()
    return predictor, predictor.predict([variant], {"FAKE1": protein},
                                        ["HLA-A*02:01"])


def test_a_real_prediction_that_bound_nothing_reports_no_mean(monkeypatch):
    predictor, neoantigens = _poly_basic_run(monkeypatch)

    assert predictor.binding_method == "pwm-fallback"
    summary = NeoantigenPredictor.summary(neoantigens)

    # Measured 2026-12-02: 38 peptide windows, none of them a binder.
    assert summary["total"] == 38
    assert summary["non_binders"] == 38
    assert summary["mean_agretopicity"] is None
    assert summary["mean_agretopicity_n"] == 0


def test_that_runs_records_carried_an_agretopicity_of_one_not_zero(
        monkeypatch):
    """The number the old summary replaced with 0.0. Every record in this
    run has a real, computed agretopicity of exactly 1.0 -- the PWM gives
    the mutant and the wild type the same affinity here -- so the true
    mean over the records is 1.0 and the reported mean was 0.0."""
    _predictor, neoantigens = _poly_basic_run(monkeypatch)

    agretopicities = [n.agretopicity for n in neoantigens]
    assert min(agretopicities) == 1.0
    assert max(agretopicities) == 1.0

    assert _old_rule(neoantigens) == 0.0


def test_a_real_prediction_that_did_bind_still_reports_a_number(monkeypatch):
    """The same end-to-end path on a peptide set the PWM can score as a
    binder: the fix must not silence a run that measured something."""
    monkeypatch.setattr(mb, "is_mhcflurry_available", lambda: False)

    # NLVPMVATV-like: L at P2 and V at the C-terminus are A*02:01's
    # anchors, and the PWM scores such windows under 500 nM.
    sequence = "NLVPMVATVNLVPMVATVNLVPMVATVNL"
    protein = ProteinInfo(gene="FAKE2", uniprot_id="Y",
                          protein_name="anchor-rich test protein",
                          sequence=sequence, length=len(sequence))
    variant = Variant(chrom="chr1", pos=1, id=".", ref="C", alt="T",
                      qual=99.0, filter_status="PASS", gene="FAKE2",
                      protein_change="p.V15L", is_coding=True,
                      is_cancer_driver=True, tumor_af=0.4)

    neoantigens = NeoantigenPredictor().predict(
        [variant], {"FAKE2": protein}, ["HLA-A*02:01"])
    summary = NeoantigenPredictor.summary(neoantigens)

    assert summary["mean_agretopicity_n"] > 0, "this run must have binders"
    assert summary["mean_agretopicity"] is not None
    assert summary["mean_agretopicity"] == _old_rule(neoantigens), (
        "a run with binders must score exactly what it scored before")


# ── the construct is gone, and the guard can prove it ────────────────

#: A sum divided by a floored count: the shape of the defect, not a
#: substring of it. Written as a pattern because this file and the
#: function's own docstring both discuss the old arithmetic, and a guard
#: that searched for the characters would fire on the explanation.
_SUM_OVER_FLOORED_COUNT = re.compile(r"/\s*max\(\s*1\s*,")


def test_the_guard_matches_the_construct_it_forbids():
    """Proof the pattern has teeth: it finds the removed code."""
    removed = ("sum(n.agretopicity for n in neoantigens if n.is_weak_binder) /\n"
               "                max(1, sum(1 for n in neoantigens "
               "if n.is_weak_binder))")

    assert _SUM_OVER_FLOORED_COUNT.search(removed)


def test_the_mean_is_no_longer_divided_by_a_floored_count():
    source = inspect.getsource(NeoantigenPredictor.summary)

    assert not _SUM_OVER_FLOORED_COUNT.search(source)


def test_the_docstring_says_what_none_means_and_what_the_zero_was():
    doc = NeoantigenPredictor.summary.__doc__ or ""

    assert "None when nothing bound" in doc
    assert "0.0 is not a neutral default" in doc
    assert "strong_binders + weak_binders" in doc, (
        "a reader needs to know what the denominator is")


# ── nothing in the package reads the key unguarded ───────────────────

def test_the_mean_has_no_consumer_that_would_choke_on_none():
    """Measured 2026-12-02: across ``cognisom/`` and ``scripts/`` the
    only mention of ``mean_agretopicity`` is this metric's own
    definition, which is why making it Optional cannot break a caller --
    the one page that reads ``summary()``
    (``dashboard/_pages/31_neoantigen_vaccine.py``) renders five other
    keys and not this one.

    If this fails, something now reads the key: make that reader
    None-safe -- ``f"{x:.2f}"`` raises on None, and printing 0.0 instead
    is what this file is about -- and list it here.
    """
    definition = REPO_ROOT / "cognisom" / "genomics" / "neoantigen_predictor.py"

    readers = []
    for directory in ("cognisom", "scripts"):
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            if path == definition or "__pycache__" in path.parts:
                continue
            if "mean_agretopicity" in path.read_text(errors="ignore"):
                readers.append(str(path.relative_to(REPO_ROOT)))

    assert readers == [], readers
