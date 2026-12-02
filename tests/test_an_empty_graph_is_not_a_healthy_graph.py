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
#
# WRITTEN BADLY THE FIRST TIME, 2026-12-02. What stood here matched two
# strings against inspect.getsource(orchestrator) and never called
# anything, so it asserted a spelling rather than a behaviour:
#
#   * the needle 'f"Graph health: {report.health_score:.2f}"' is absent
#     because the fixed line reads the score into a local first and
#     formats `{score:.2f}`. It was true by refactor, and would stay
#     true however the line behaved.
#   * "0 entities scanned" in src is satisfied by any occurrence,
#     including a comment.
#
# Measured against two deliberately broken copies of orchestrator.py,
# outside the repo: with the None branch deleted and the explanation
# left behind as a comment, the old guard PASSED while an unreached
# store rendered as "Error: unsupported format string passed to
# NoneType.__for" and the agent was reported as failed.
#
# So the line is exercised. A stub agent is injected into the
# orchestrator's own cache, which is the only way to reach that
# rendering without an EntityStore and real I/O: it is a one-line
# expression inside a 60-line dispatch, with no named function to call.
# Extracting `_format_graph_health(score)` there would let this drop the
# private attributes; until then, the dispatch, the formatting and the
# exception handling exercised here are all the real thing.


class _StubGraphAgent:
    """Stands in for KnowledgeGraphAgent. Returns the report it is given."""

    def __init__(self, report):
        self._report = report

    def maintain(self, auto_fix=False):
        return self._report


class _OldRuleReport(GraphMaintenanceReport):
    """The report as it scored before the fix, for the consumer's sake.

    Feeding this through the real orchestrator shows what the user used
    to read, and proves the assertions below are reading that line's
    output rather than a constant of their own.
    """

    @property
    def health_score(self):
        total = (self.duplicates_found + self.orphans_found
                 + self.contradictions_found * 2)
        if self.entities_scanned == 0:
            return 1.0
        return 1.0 - min(total / self.entities_scanned, 0.5)


def _agent_result_for(report):
    """What the orchestrator reports for a knowledge-graph run."""
    from cognisom.agents.orchestrator import AgentOrchestrator

    orch = AgentOrchestrator(store=None, auto_fix=False)
    orch._agents["knowledge_graph"] = _StubGraphAgent(report)
    return orch._run_agent("knowledge_graph")


def test_the_orchestrator_tells_the_user_the_store_was_not_reached():
    result = _agent_result_for(GraphMaintenanceReport(entities_scanned=0))

    assert result.summary == "Graph health: UNKNOWN (0 entities scanned)"
    # Neither a perfect score nor a crash: formatting None with :.2f
    # raises, and _run_agent swallows that into "Error: ..." and a
    # failed agent, which is how the half-fixed version read.
    assert result.success is True
    assert result.error is None


def test_the_old_rule_reached_the_user_as_a_perfect_score():
    """The regression, demonstrated through the real rendering."""
    assert _agent_result_for(_OldRuleReport(entities_scanned=0)).summary == (
        "Graph health: 1.00")
    assert _agent_result_for(GraphMaintenanceReport(entities_scanned=0)
                             ).summary == (
        "Graph health: UNKNOWN (0 entities scanned)")


def test_the_orchestrator_still_prints_a_real_score():
    """The fix must not have cost the number that was worth printing."""
    assert _agent_result_for(
        GraphMaintenanceReport(entities_scanned=500)).summary == (
        "Graph health: 1.00")
    # 50 unresolved duplicates in 500 entities: 1.0 - 0.1.
    assert _agent_result_for(
        GraphMaintenanceReport(entities_scanned=500, duplicates_found=50)
    ).summary == "Graph health: 0.90"
    assert _agent_result_for(
        GraphMaintenanceReport(entities_scanned=500, duplicates_found=50,
                               duplicates_merged=50)
    ).summary == "Graph health: 1.00"


def test_an_unknown_graph_still_counts_as_a_healthy_orchestrator_run():
    """A HOLE, pinned so it is not forgotten. Delete this when it closes.

    OrchestrationSummary.overall_status is DEGRADED only on a failed
    agent and NEEDS_ATTENTION only above ten issues, and an unreached
    store is neither: measured 2026-12-02, a run whose only agent
    reported "Graph health: UNKNOWN" came back HEALTHY. The detail line
    does say UNKNOWN, so the information is on the page, but the
    one-word status is the same defect one level up.

    The fix belongs in agents/orchestrator.py, which this change does
    not own: OrchestrationSummary needs to carry an unknown count and
    overall_status has to report it.
    """
    from cognisom.agents.orchestrator import AgentOrchestrator

    orch = AgentOrchestrator(store=None)
    orch._agents["knowledge_graph"] = _StubGraphAgent(
        GraphMaintenanceReport(entities_scanned=0))
    summary = orch.run_agents(["knowledge_graph"])

    assert summary.overall_status == "HEALTHY"      # ... and it should not be
    assert "UNKNOWN" in summary.summary()           # the detail line, at least
