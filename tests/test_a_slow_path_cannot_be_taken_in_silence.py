"""Falling back to per-peptide scoring is recorded, not merely logged.

``_warm_binding_cache`` scores every peptide-allele pair in one
MHCflurry call because the per-invocation overhead dwarfs the marginal
cost of another peptide. Its own docstring records what happens without
it: "the same loop took long enough to blow a 120s test timeout".

There are two ways out of that batch -- the call raises, or it returns
the wrong number of results and is discarded rather than pairing
peptides with other peptides' affinities. Both were a
``logger.warning`` and a bare ``return``.

A warning is not observable. This degradation changes NOTHING about the
answer -- same scorer, same affinities -- and only how long it takes, so
there is no wrong value for a test to catch. The symptom is that SOME
OTHER test times out, which on 2026-12-07 sent a day into bisecting CI
over four hanging tests in two files that had nothing to do with the
change.

That is the same reason the skip counters in PredictionDiagnostics
exist: an empty neoantigen list could not distinguish "no presentable
mutations" from "could not evaluate these mutations". This file asserts
the counter in BOTH directions -- clean when the batch works, set when
it does not -- because a flag that is never observed to flip is not a
guard.
"""

from __future__ import annotations

import pytest

from cognisom.genomics.gene_protein_mapper import BUILTIN_PROTEINS
from cognisom.genomics.neoantigen_predictor import NeoantigenPredictor
from cognisom.genomics.vcf_parser import Variant

HLA = ["HLA-A*02:01", "HLA-B*07:02"]


def _variant(gene: str, protein_change: str) -> Variant:
    return Variant(
        chrom="chr1", pos=1, id=".", ref="A", alt="T", qual=99.0,
        filter_status="PASS", gene=gene, protein_change=protein_change,
        is_coding=True, is_cancer_driver=True,
    )


def _predict(predictor):
    return predictor.predict(
        cancer_mutations=[_variant("AR", "p.T877A")],
        affected_proteins={"AR": BUILTIN_PROTEINS["AR"]},
        hla_alleles=HLA,
    )


def _force_batch_attempted(monkeypatch):
    """Make the batch path run even where MHCflurry is not installed.

    Without this the PWM machine returns before batching -- which is
    correct, pure arithmetic needs no batch -- and these tests would
    pass by never reaching the code they are about.
    """
    import cognisom.genomics.mhcflurry_binding as mb
    monkeypatch.setattr(mb, "is_mhcflurry_available", lambda: True)


# ── the claim: a working batch leaves no mark ────────────────────────


def test_a_normal_prediction_does_not_fall_back(monkeypatch):
    """The flag defaults to False, so asserting it alone would pass on a
    machine that never attempted a batch -- which is every machine
    without MHCflurry, where the PWM path returns before batching and is
    right to. So this also asserts the batch was REACHED, and skips
    where it cannot be.
    """
    import cognisom.genomics.mhcflurry_binding as mb
    if not mb.is_mhcflurry_available():
        pytest.skip(
            "MHCflurry is not usable here, so there is no batch to take: "
            "the PWM fallback is pure arithmetic and skips batching by "
            "design. Run under $HOME/.venvs/mhcflurry to exercise this.")

    calls = []
    real = mb.predict_binding_batch

    def _counted(peptides, alleles):
        calls.append(len(peptides))
        return real(peptides, alleles)

    monkeypatch.setattr(mb, "predict_binding_batch", _counted)

    predictor = NeoantigenPredictor()
    assert _predict(predictor), "the fixture produced no neoantigens"

    assert calls, (
        "the batched scorer was never called, so this test proved "
        "nothing about the fast path")
    diag = predictor.diagnostics
    assert diag.batch_scoring_fell_back is False, (
        "a normal prediction took the slow per-peptide path; that is the "
        "120 s-timeout hazard _warm_binding_cache exists to prevent",
        diag.batch_scoring_failure)
    assert diag.batch_scoring_failure is None


# ── and it can fail: both exits are recorded ─────────────────────────


def test_a_batch_that_raises_is_recorded(monkeypatch):
    """The answers stay correct -- it is the same scorer -- so only the
    counter can tell anyone this happened."""
    import cognisom.genomics.mhcflurry_binding as mb
    _force_batch_attempted(monkeypatch)

    def _boom(peptides, alleles):
        raise RuntimeError("session is gone")

    monkeypatch.setattr(mb, "predict_binding_batch", _boom)

    predictor = NeoantigenPredictor()
    result = _predict(predictor)

    diag = predictor.diagnostics
    assert diag.batch_scoring_fell_back is True
    assert "RuntimeError" in (diag.batch_scoring_failure or "")
    assert "session is gone" in (diag.batch_scoring_failure or "")
    # The point of recording rather than raising: the run still works.
    assert result, "the per-peptide fallback should still produce answers"


def test_a_short_batch_is_recorded(monkeypatch):
    """Discarding the batch is the RIGHT call -- pairing peptides with
    other peptides' affinities would be worse than being slow -- but it
    must not be silent."""
    import cognisom.genomics.mhcflurry_binding as mb
    _force_batch_attempted(monkeypatch)
    monkeypatch.setattr(mb, "predict_binding_batch",
                        lambda peptides, alleles: [])

    predictor = NeoantigenPredictor()
    assert _predict(predictor)

    diag = predictor.diagnostics
    assert diag.batch_scoring_fell_back is True
    assert "0 results" in (diag.batch_scoring_failure or "")


# ── it reaches a reader ──────────────────────────────────────────────


def test_the_fallback_reaches_the_report(monkeypatch):
    import cognisom.genomics.mhcflurry_binding as mb
    _force_batch_attempted(monkeypatch)
    monkeypatch.setattr(
        mb, "predict_binding_batch",
        lambda peptides, alleles: (_ for _ in ()).throw(
            ValueError("no models")))

    predictor = NeoantigenPredictor()
    _predict(predictor)
    report = predictor.diagnostics.to_dict()

    assert report["batch_scoring_fell_back"] is True
    assert "ValueError" in report["batch_scoring_failure"]


def test_a_clean_run_reports_the_flag_too():
    """Absent is not the same as false. A report that omits the key
    cannot be used to assert the fast path ran."""
    predictor = NeoantigenPredictor()
    _predict(predictor)
    report = predictor.diagnostics.to_dict()

    assert "batch_scoring_fell_back" in report
    assert report["batch_scoring_fell_back"] is False
    assert report["batch_scoring_failure"] is None
