"""A health score that cannot report ill health.

``GraphMaintenanceReport.health_score`` returned 1.0 whenever
``entities_scanned`` was 0, so a scan that reached no entities at all --
an empty store, a wrong path, a store that failed to open -- printed
"Knowledge Graph HEALTHY (score: 1.00)" and agents/orchestrator.py
rendered "Graph health: 1.00". That is the most reassuring possible
summary of having looked at nothing, and it is reachable: the production
entity library is never empty, so a zero there means the scan did not
find the store.

Three smaller faults in the same property, each fixed here:

* it counted issues FOUND, not issues LEFT, so a run that merged every
  duplicate it found scored exactly the same as one that merged none.
  The agent doing its job could not move its own health number.
* ``missing_links_found`` was absent from the total with nothing saying
  so, so a graph could be missing any number of links and still score 1.
* the penalty is capped at 0.5, so the real range is 0.5-1.0 while the
  docstring advertised 0-1. The cap stays, because a few pathological
  entities should not swamp the score, but 0.5 means "at the floor"
  rather than "half healthy" and ``health_is_capped`` now says which.

These tests construct reports directly -- no store, no I/O.
"""
from __future__ import annotations

import pytest

from cognisom.agents.knowledge_graph_agent import GraphMaintenanceReport


# ── the headline: nothing scanned is not perfect health ──────────────

def test_a_scan_that_saw_no_entities_reports_unknown_not_perfect():
    report = GraphMaintenanceReport(entities_scanned=0)

    assert report.health_score is None


def test_the_old_rule_would_have_called_an_empty_store_healthy():
    """What the number used to be, reconstructed, so the fix has teeth."""
    def old_rule(r):
        total = (r.duplicates_found + r.orphans_found
                 + r.contradictions_found * 2)
        if r.entities_scanned == 0:
            return 1.0
        return 1.0 - min(total / r.entities_scanned, 0.5)

    empty = GraphMaintenanceReport(entities_scanned=0)

    assert old_rule(empty) == 1.0
    assert empty.health_score is None


def test_the_summary_says_the_store_was_not_reached():
    text = GraphMaintenanceReport(entities_scanned=0).summary()

    assert "UNKNOWN" in text
    assert "HEALTHY" not in text.split("\n")[0].replace("UNKNOWN", "")
    assert "not that it is" in text      # ...clean


def test_a_populated_clean_graph_still_scores_one():
    """The fix must not make a genuinely clean graph look unknown."""
    report = GraphMaintenanceReport(entities_scanned=500)

    assert report.health_score == 1.0
    assert "HEALTHY" in report.summary()


# ── fixing issues has to improve the score ───────────────────────────

def test_merging_every_duplicate_restores_the_score():
    found = GraphMaintenanceReport(entities_scanned=100, duplicates_found=20)
    fixed = GraphMaintenanceReport(entities_scanned=100, duplicates_found=20,
                                   duplicates_merged=20)

    assert found.health_score < 1.0
    assert fixed.health_score == 1.0, (
        "a run that merged every duplicate it found scores the same as "
        "one that merged none; the agent cannot show its own work")


def test_linking_orphans_and_adding_links_also_counts():
    before = GraphMaintenanceReport(entities_scanned=100, orphans_found=10,
                                    missing_links_found=10)
    after = GraphMaintenanceReport(entities_scanned=100, orphans_found=10,
                                   orphans_linked=10, missing_links_found=10,
                                   missing_links_added=10)

    assert before.health_score < after.health_score
    assert after.health_score == 1.0


def test_missing_links_are_counted_at_all():
    """They were excluded from the total, so any number of them scored 1."""
    report = GraphMaintenanceReport(entities_scanned=100,
                                    missing_links_found=40)

    assert report.health_score is not None
    assert report.health_score < 1.0


def test_a_contradiction_is_weighted_double_and_never_resolved():
    one = GraphMaintenanceReport(entities_scanned=100, contradictions_found=1)
    dup = GraphMaintenanceReport(entities_scanned=100, duplicates_found=1)

    assert one.health_score is not None and dup.health_score is not None
    assert (1.0 - one.health_score) == pytest.approx(
        2 * (1.0 - dup.health_score))


# ── the range is 0.5 to 1.0, and says so ─────────────────────────────

def test_the_score_never_falls_below_the_documented_floor():
    catastrophic = GraphMaintenanceReport(entities_scanned=10,
                                          duplicates_found=10_000)

    assert catastrophic.health_score == 0.5
    assert catastrophic.health_is_capped is True


def test_a_capped_score_says_so_in_the_summary():
    text = GraphMaintenanceReport(entities_scanned=10,
                                  duplicates_found=10_000).summary()

    assert "penalty floor" in text


def test_a_healthy_graph_is_not_reported_as_capped():
    assert GraphMaintenanceReport(entities_scanned=100).health_is_capped is False
    assert GraphMaintenanceReport(entities_scanned=0).health_is_capped is False


def test_the_docstring_no_longer_claims_a_zero_to_one_range():
    doc = GraphMaintenanceReport.health_score.__doc__ or ""

    assert "0.5-1.0" in doc
    assert "0-1, higher is better" not in doc


# ── the consumer that rendered it ────────────────────────────────────

def test_the_orchestrator_does_not_format_none_as_a_score():
    """agents/orchestrator.py reads health_score into a user-facing
    summary line. Formatting None with :.2f raises, and printing 1.00
    for an unreached store is what this whole file is about."""
    import inspect

    from cognisom.agents import orchestrator

    src = inspect.getsource(orchestrator)
    assert 'f"Graph health: {report.health_score:.2f}"' not in src
    assert "0 entities scanned" in src
