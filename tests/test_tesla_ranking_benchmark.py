"""The TESLA benchmark result, and the claims it is allowed to support.

These tests pin the CLAIM in each case and the number beside it, so a
re-run that moves a figure slightly fails on the figure while a re-run
that reverses a conclusion fails on the conclusion.

Half of them exist to stop the result being overstated. The temptation
with a good external number is to let it become "we placed sixth of
twenty-five", and the test suite is where that gets refused.
"""

import re
from pathlib import Path

import pytest

from cognisom.validation import tesla_ranking_benchmark as bench


# --- what the result is ---

def test_the_prespecified_band_held():
    """P1 and P2 were written before any score and both hold.

    The band was [0.086, 0.30]: above twice the median base rate, below
    the top teams. 0.267 sits inside it, near the top.
    """
    v = bench.verdict()
    assert v["P1_beats_twice_base_rate"], v
    assert v["P2_below_top_teams"], v
    assert v["prespecified_band_held"], v
    assert v["median_auprc"] == pytest.approx(0.267, abs=0.001)


def test_the_verdict_is_judged_from_the_values_not_the_stored_median():
    """`verdict` takes per-patient values so a re-run is judged, not eyeballed."""
    assert bench.verdict([0.05] * 6)["P1_beats_twice_base_rate"] is False
    assert bench.verdict([0.50] * 6)["P2_below_top_teams"] is False
    # And the stored numbers are what the default reproduces.
    assert bench.verdict()["median_auprc"] == pytest.approx(
        bench.SHIPPED_MEDIAN, abs=0.001)


def test_every_patient_beats_its_own_base_rate():
    """The signal is present in all six, not carried by one.

    A median can hide a patient ranked worse than chance. None is.
    """
    for pid, auprc in bench.SHIPPED_AUPRC.items():
        rows, pos = bench.CLASS_BALANCE[pid]
        assert auprc > pos / rows, (pid, auprc, pos / rows)


def test_the_assay_ranks_targets_worse_than_the_prediction():
    """Measured binding affinity is a WORSE ranking than predicted
    presentation, on the same 503 rows: 0.116 against 0.270.

    This is the finding that does not depend on the leaderboard, and the
    quantitative form of "binding is necessary and far from sufficient".
    """
    like = bench.LIKE_FOR_LIKE_503
    assert like["presentation"] > like["measured_affinity"]
    assert like["presentation"] == pytest.approx(0.270, abs=0.001)
    assert like["measured_affinity"] == pytest.approx(0.116, abs=0.001)
    assert bench.verdict()["beats_the_assay"]


def test_a_ten_peptide_panel_is_enriched_several_fold():
    """Top 10 per patient: 14 of 37 positives, 23% precision on a 6.1%
    base rate -- 3.8x. This is the number a vaccine panel cares about."""
    assert bench.TOP_K_RECALL[10] == 14
    assert bench.top_k_precision(10) == pytest.approx(0.233, abs=0.002)
    assert bench.top_k_enrichment(10) > 3.0
    # Recall rises and precision falls as the panel grows.
    ks = sorted(bench.TOP_K_RECALL)
    assert [bench.TOP_K_RECALL[k] for k in ks] == sorted(
        bench.TOP_K_RECALL[k] for k in ks)
    assert bench.top_k_precision(5) > bench.top_k_precision(20)


# --- what the result is NOT allowed to say ---

def test_the_leaderboard_comparison_is_not_like_for_like_and_says_so():
    """The teams called variants and predicted peptides; this test was
    handed the peptides. The module must carry that limit, because a
    placement without it is a misleading claim."""
    v = bench.verdict()
    assert "not" in v["limit"].lower()
    assert "like-for-like" in v["limit"].lower()
    assert "rank" in v["limit"].lower()
    assert "harder problem" in bench.__doc__


def test_most_teams_were_scored_on_fewer_than_six_patients():
    """Which is why the pooled median is the wrong comparator.

    Only 5 of 25 teams were scored on all 6 patients, so a placement
    against the other 20 compares different patient sets.
    """
    assert len(bench.TEAM_MEDIANS) == 25
    assert len(bench.ALL_SIX_TEAMS) == 5
    assert sum(1 for _, _, n in bench.TEAM_MEDIANS if n < 6) == 20
    # The honest comparison, and the loose one, differ a lot.
    assert bench.teams_above() == 5
    assert bench.all_six_teams_above() == 1


def test_presentation_over_affinity_is_not_established_by_this_test():
    """The median prefers presentation; four of six patients prefer raw
    affinity. With six patients that is not a result, and the module
    must not let the ranking choice claim this as support."""
    winners = list(bench.PRESENTATION_VS_AFFINITY.values())
    assert winners.count("affinity") == 4
    assert winners.count("presentation") == 2
    # The medians are close enough that four patients can disagree.
    alt = bench.ALTERNATIVE_MEDIANS
    assert abs(alt["presentation_score"] - alt["mhcflurry_affinity_nm"]) < 0.05
    assert "NOT established by this test" in bench.__doc__


def test_the_refuted_secondary_prediction_is_reported_refuted():
    """presentation x abundance LOST (0.151 against 0.303) and is recorded
    as refuted, not quietly dropped and not rescued with a transform."""
    assert "REFUTED" in bench.__doc__
    doc = bench.__doc__
    assert "0.151" in doc and "0.303" in doc
    # The reason a rescue is refused is stated, not just the refusal.
    assert "fitting" in doc


def test_the_spread_travels_with_the_median():
    """Patient 10 carries 3 positives, so the width is the honest figure.

    An order statistic over six patients with 3-13 positives each is not
    a tight number; a caller that sees only the median would not know.
    """
    v = bench.verdict()
    lo, hi = v["spread"]
    assert (lo, hi) == (pytest.approx(0.103, abs=0.001),
                        pytest.approx(0.391, abs=0.001))
    assert hi - lo > 0.25
    assert v["n_patients"] == 6


def test_the_training_overlap_is_settled_in_the_docstring():
    """A held-out claim needs the overlap check beside it, including the
    non-vacuity proof -- a 0% overlap and a broken matcher look alike."""
    doc = bench.__doc__
    assert "1 appears in any MHCflurry 2.0 training set" in doc
    assert "KIVEMSTSK" in doc
    assert "biases against us" in doc
    assert "500/500" in doc or "positive control" in doc


# --- provenance ---

def test_the_source_is_cited_with_a_resolvable_identifier():
    assert "33038342" in bench.TESLA_SOURCE
    assert "10.1016/j.cell.2020.09.015" in bench.TESLA_SOURCE
    assert re.search(r"Wells 20\d\d", bench.TESLA_SOURCE)


def test_the_class_balance_matches_the_published_table():
    """608 rows, 37 positives, 6 patients -- parsed, not quoted."""
    assert sum(n for n, _ in bench.CLASS_BALANCE.values()) == 608
    assert sum(p for _, p in bench.CLASS_BALANCE.values()) == 37
    assert bench.TOTAL_POSITIVES == 37
    assert set(bench.CLASS_BALANCE) == set(bench.PATIENTS)
    # Patient ids are 1,2,3,10,12,16 -- not 1-6.
    assert sorted(bench.PATIENTS, key=int) == ["1", "2", "3", "10", "12", "16"]


def test_the_peptide_level_table_is_not_committed():
    """Wells 2020 is not open access. The repo holds aggregates and a
    fetcher; redistributing the supplement is not ours to do."""
    root = Path(__file__).resolve().parent.parent
    bench_dir = root / "scripts" / "tesla_benchmark"
    assert bench_dir.is_dir()
    assert (bench_dir / "fetch.sh").exists()
    ignored = (bench_dir / ".gitignore").read_text()
    assert "downloads/" in ignored
    assert "labels.tsv" in ignored
    # No peptide sequence anywhere in the tracked tree of this benchmark.
    for path in list(bench_dir.rglob("*.py")) + list(bench_dir.rglob("*.md")):
        if "downloads" in path.parts:
            continue
        text = path.read_text()
        assert "ASSFLKSFY" not in text, path


def test_an_affinity_is_negated_before_it_is_ranked():
    """The direction trap, pinned where it was stepped in.

    Lower nM is a better binder. Ranked descending by mistake, netMHCpan
    scored 0.045 -- below the base rate -- because that is the
    anti-ranking. Corrected it is 0.201.
    """
    alt = bench.ALTERNATIVE_MEDIANS
    base = bench.TOTAL_POSITIVES / 608
    for name, value in alt.items():
        assert value > base, (name, value, base)
    assert alt["netmhcpan_affinity_nm"] == pytest.approx(0.201, abs=0.001)
    readme = (Path(__file__).resolve().parent.parent / "scripts"
              / "tesla_benchmark" / "README.md").read_text()
    assert "negated" in readme
