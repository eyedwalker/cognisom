"""The GIAB benchmark turned a missing file into a flawless caller.

`bcftools isec -p DIR` writes 0000.vcf (truth only, false negatives),
0001.vcf (calls only, false positives) and 0002.vcf (both, true
positives). Every count was read with

    FN=$(grep -cv "^#" DIR/0000.vcf 2>/dev/null || echo 0)

and in Python with `count_variants`, which shells out to the same thing.
`|| echo 0` makes a file that bcftools never produced indistinguishable
from one that is genuinely empty, and it suppresses the only error
reporting the script has, because the shell pipeline then exits 0.

Both ways of failing are wrong and ONE OF THEM FLATTERS:

* every file missing -> tp=fp=fn=0 -> `calculate_metrics` divided by
  `max(1, 0)` and returned precision 0.0, recall 0.0, F1 0.0. An
  undefined ratio printed as a measured zero.
* only 0001.vcf missing -> fp=0 with tp intact -> **precision exactly
  1.0**. Only 0000.vcf missing -> **recall exactly 1.0**. A partial
  failure of the comparison reads as a perfect variant caller, on a page
  that cites Zook et al. 2019 next to the number.

The same shape sat three levels up in `build_benchmark_result`, which
read `raw.get("overall_fp", 0)` -- so an output section the parser never
saw also became a zero, and therefore also a 1.0.

These tests use real temporary files and a stubbed raw dict. No bcftools,
no network, no GPU.
"""
from __future__ import annotations

import re

import pytest

from cognisom.validation.giab_benchmark import (
    GIABBenchmarkRunner,
    calculate_metrics,
    count_variants,
)

VCF_BODY = """##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
chr1\t100\t.\tA\tG\t50\tPASS\t.
chr1\t200\t.\tC\tT\t50\tPASS\t.
chr1\t300\t.\tG\tA\t50\tPASS\t.
"""

HEADER_ONLY = """##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO
"""


def _old_rule(tp, fp, fn):
    """The arithmetic this file removes, reconstructed."""
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(0.0001, precision + recall)
    return precision, recall, f1


# ── counting: absent is not empty ────────────────────────────────────

def test_a_file_bcftools_never_produced_counts_as_unknown(tmp_path):
    missing = tmp_path / "0001.vcf"

    assert count_variants(str(missing)) is None


def test_a_genuinely_empty_file_counts_as_zero(tmp_path):
    empty = tmp_path / "0001.vcf"
    empty.write_text(HEADER_ONLY)

    assert count_variants(str(empty)) == 0


def test_a_populated_file_counts_its_records(tmp_path):
    vcf = tmp_path / "0002.vcf"
    vcf.write_text(VCF_BODY)

    assert count_variants(str(vcf)) == 3


def test_headers_are_not_counted_as_variants(tmp_path):
    vcf = tmp_path / "0002.vcf"
    vcf.write_text(VCF_BODY)

    assert count_variants(str(vcf)) == 3, "## and # lines must not count"


# ── metrics: undefined is not zero, and is not one either ────────────

def test_nothing_compared_gives_no_metrics_at_all():
    precision, recall, f1 = calculate_metrics(0, 0, 0)

    assert precision is None
    assert recall is None
    assert f1 is None


def test_the_old_rule_printed_that_as_a_measured_zero():
    assert _old_rule(0, 0, 0) == (0.0, 0.0, 0.0)


def test_a_missing_false_positive_count_does_not_become_perfect_precision():
    """The flattering failure. fp unknown must not read as fp == 0."""
    precision, recall, _f1 = calculate_metrics(1000, None, 5)

    assert precision is None, "unknown false positives cannot give a precision"
    assert recall == pytest.approx(1000 / 1005), "recall is still computable"


def test_a_missing_false_negative_count_does_not_become_perfect_recall():
    precision, recall, _f1 = calculate_metrics(1000, 5, None)

    assert recall is None
    assert precision == pytest.approx(1000 / 1005)


def test_the_old_rule_would_have_called_those_perfect():
    assert _old_rule(1000, 0, 5)[0] == 1.0
    assert _old_rule(1000, 5, 0)[1] == 1.0


def test_a_real_confusion_matrix_is_scored_exactly_as_before():
    """The fix must not move a genuine result."""
    precision, recall, f1 = calculate_metrics(9990, 10, 20)

    assert precision == pytest.approx(9990 / 10000)
    assert recall == pytest.approx(9990 / 10010)
    assert f1 == pytest.approx(
        2 * (9990 / 10000) * (9990 / 10010)
        / ((9990 / 10000) + (9990 / 10010)))


def test_a_caller_that_got_everything_wrong_still_scores_zero():
    """tp == 0 with real fp and fn is DEFINED and is genuinely zero --
    that must not be confused with nothing having been compared."""
    precision, recall, f1 = calculate_metrics(0, 50, 50)

    assert precision == 0.0
    assert recall == 0.0
    assert f1 == 0.0


def test_a_perfect_caller_is_still_allowed_to_score_one():
    precision, recall, f1 = calculate_metrics(100, 0, 0)

    assert (precision, recall, f1) == (1.0, 1.0, 1.0)


# ── one implementation, not two ──────────────────────────────────────

def test_the_runner_script_shares_the_one_implementation():
    """`calculate_metrics` and `count_variants` were duplicated verbatim
    in run_giab_comparison.py, so fixing one left the other wrong."""
    from cognisom.validation import giab_benchmark, run_giab_comparison

    assert run_giab_comparison.calculate_metrics is giab_benchmark.calculate_metrics
    assert run_giab_comparison.count_variants is giab_benchmark.count_variants


# ── the generated shell no longer hides a missing file ───────────────

def test_the_remote_script_does_not_swallow_a_missing_file():
    bench = GIABBenchmarkRunner.__new__(GIABBenchmarkRunner)
    script = bench._comparison_script("/tmp/calls.vcf")

    # Target the defect's FORM, not the substring: the script carries a
    # comment explaining what it replaced, and that comment contains the
    # old idiom. A bare `"|| echo 0" not in script` fired on the
    # explanation -- the same mistake this session has now made five
    # times, and the reason guards should forbid the construct and not
    # the characters.
    assert not re.search(r"=\$\([^)]*echo 0", script), (
        "a count is still falling back to echo 0, so a missing isec "
        "output reads as zero variants")
    assert "count_or_na" in script, "counts must go through the helper"
    assert "echo NA" in script, "the helper needs a sentinel for 'no file'"


def test_the_parser_reads_the_sentinel_as_missing():
    bench = GIABBenchmarkRunner.__new__(GIABBenchmarkRunner)
    raw = bench._parse_comparison_output(
        "=== OVERALL ===\nTP=9990 FP=NA FN=20\n=== DONE ===")

    assert raw["overall_tp"] == 9990
    assert raw["overall_fn"] == 20
    assert raw["overall_fp"] is None, "NA must not survive as a string"


# ── and the result object refuses to invent a stratum ────────────────

def test_a_section_the_parser_never_saw_is_not_a_zero():
    bench = GIABBenchmarkRunner.__new__(GIABBenchmarkRunner)
    # overall_fp absent entirely: the section failed or was never emitted.
    br = bench.build_benchmark_result({"overall_tp": 9990, "overall_fn": 20})

    assert br.false_positives is None
    assert br.precision is None, (
        "raw.get('overall_fp', 0) used to make this 1.0")


def test_an_exported_result_shows_null_rather_than_a_number():
    bench = GIABBenchmarkRunner.__new__(GIABBenchmarkRunner)
    br = bench.build_benchmark_result({"overall_tp": 9990, "overall_fn": 20})

    exported = br.to_dict()

    assert exported["accuracy"]["precision"] is None
    assert exported["accuracy"]["recall"] is not None
