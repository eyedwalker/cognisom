"""A grade computed against an uncited series is not a validation result.

``cognisom/eval/simulation_accuracy.py`` used to manufacture its own input:
``_run_simulation`` returned the benchmark's OBSERVED values perturbed by
+/-10% whenever no engine was passed, and nothing in the repo passed one, so
every report compared the ground truth against itself and graded it "A". That
half was fixed earlier and the comments at ``_run_simulation`` and
``_evaluate_benchmark`` record it.

**The citations outlived the fabricated values.** Eight of the nine built-in
benchmarks carried PMIDs 12345678, 23456789, 34567890, 45678901, 56789012,
67890123, 78901234 and 89012345 -- each the previous digit string rotated one
place. Three resolve on PubMed to real but unrelated papers (12345678 is a
1994 population-policy declaration, cited here as the source of an LNCaP
growth curve); five resolve to nothing. The ninth named a vendor, not a
measurement.

That mattered because the grade has a real consumer: ``run_manager.py`` is the
one caller that passes an engine, its grade lands on ``run.accuracy_grade``,
and that renders on the Researcher page and in the paper generator. The day
the engine path yields numbers, the first real grade this library ever stored
would have been computed against nine data series with no provenance at all.

So: a benchmark must say ``"verified": True`` to be graded, and a report that
graded nothing says so.

The second test here is the one that would have caught the original: a
sequential-digit check on the citations themselves. ``test_the_grade_is_not_a
_letter_when_nothing_was_evaluated`` guards the defect this change exposed --
with zero evaluated, ``pass_rate`` is 0.0 and every threshold fell through to
**"F"**, so a report that checked nothing diagnosed a comprehensive failure.
A grade asserted on no evidence is the same defect as the manufactured "A",
pointed the other way.
"""

from __future__ import annotations

import re

from cognisom.eval.simulation_accuracy import (
    AccuracyReport, SimulationEvaluator, UNVERIFIED_SOURCE)


def _builtins():
    return SimulationEvaluator()._get_builtin_benchmarks()


def test_no_builtin_benchmark_cites_a_fabricated_identifier():
    """The tell was the SHAPE of the number, so that is what this checks.

    Eight consecutive PMIDs each one rotation of the last is not a citation
    pattern any literature produces.
    """
    sources = [str(b.get("source", "")) for b in _builtins()]
    assert sources, "no built-in benchmarks; this test needs re-pointing"

    for src in sources:
        digits = re.findall(r"\d{7,9}", src)
        for d in digits:
            runs = all(int(d[i + 1]) == (int(d[i]) + 1) % 10
                       for i in range(len(d) - 1))
            assert not runs, (
                f"{src!r} cites {d}, whose digits are consecutive -- that is "
                "a fabricated identifier, not a PMID")

    # and the specific eight, by value, so a re-introduction fails loudly
    for fake in ("12345678", "23456789", "34567890", "45678901",
                 "56789012", "67890123", "78901234", "89012345"):
        assert not any(fake in s for s in sources), f"PMID {fake} is back"


def test_every_builtin_benchmark_declares_itself_unverified():
    """Not one of the nine has a source anybody has checked."""
    bms = _builtins()
    assert len(bms) == 9, len(bms)
    for b in bms:
        assert b.get("verified") is False, (
            f"{b.get('name')!r} claims verified={b.get('verified')!r}; no "
            "built-in benchmark has a checked source")
    # eight share the marker; the ninth names a vendor and no record
    assert sum(1 for b in bms if b.get("source") == UNVERIFIED_SOURCE) == 8


def test_an_unverified_benchmark_is_skipped_not_graded():
    """The property: no provenance, no grade.

    Skipping moves neither numerator nor denominator, so an uncited series
    cannot contribute a pass OR a failure.
    """
    report = SimulationEvaluator().evaluate_against_benchmarks(engine=None)

    assert report.benchmarks_evaluated == 0, report.benchmarks_evaluated
    assert report.benchmarks_passed == 0
    assert report.benchmarks_failed == 0
    assert report.benchmarks_skipped == 9, report.benchmarks_skipped
    for c in report.comparisons:
        assert c.skipped and not c.passed, c.benchmark_name
        assert "not verified" in c.notes, c.notes


def test_a_verified_benchmark_is_still_graded():
    """The gate must not be a blanket off switch.

    Without this, setting every benchmark unverified and calling it fixed
    would pass the test above -- the check has to show that verification is
    what decides, not that grading is simply dead.
    """
    ev = SimulationEvaluator()
    ev._benchmarks = [{
        "name": "a cited series",
        "source": "PMID:11586096",       # Movsas, real and already cited here
        "verified": True,
        "category": "metabolic",
        "metric": "oxygen_rate",
        "data_points": [(0, 10.0), (24, 12.0)],
        "tolerance": 25.0,
    }]
    report = ev.evaluate_against_benchmarks(engine=None)

    # No engine, so it FAILS rather than being skipped: that is the point.
    # _run_simulation refuses to invent values, so the comparison is a real
    # failure and counts in the denominator.
    assert report.benchmarks_skipped == 0, report.benchmarks_skipped
    assert report.benchmarks_evaluated == 1, report.benchmarks_evaluated
    assert report.benchmarks_failed == 1
    assert report.comparisons[0].error, "the refusal should be recorded"


def test_the_grade_is_not_a_letter_when_nothing_was_evaluated():
    """F on no evidence is the same defect as A on no evidence."""
    empty = AccuracyReport(benchmarks_evaluated=0, benchmarks_skipped=9)
    assert empty.overall_grade == "N/A", empty.overall_grade
    assert empty.overall_grade == AccuracyReport.NOT_EVALUATED

    # a real failure still grades F, so the N/A is not swallowing failures
    failed = AccuracyReport(benchmarks_evaluated=4, benchmarks_passed=0,
                            benchmarks_failed=4)
    assert failed.overall_grade == "F", failed.overall_grade

    graded = AccuracyReport(benchmarks_evaluated=10, benchmarks_passed=10)
    assert graded.overall_grade == "A", graded.overall_grade


def test_a_report_that_graded_nothing_does_not_diagnose_the_model():
    """It used to say "comprehensive recalibration needed" having measured
    nothing at all."""
    report = SimulationEvaluator().evaluate_against_benchmarks(engine=None)
    joined = " ".join(report.recommendations)

    assert "No benchmark was evaluated" in joined, report.recommendations
    assert "recalibration" not in joined.lower(), (
        "the report recommends recalibrating against benchmarks it never "
        f"ran: {report.recommendations}")
    assert "correlation" not in joined.lower(), report.recommendations
