"""
Agent Evaluator (Phase 5)
=========================

Evaluate AI agent performance for the data flywheel.
Captures agent interactions and measures quality for model distillation.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


def _mean_or_none(values: List[Optional[float]]) -> Optional[float]:
    """Mean of the values that were measured, or None if none were.

    ``np.mean`` over a list holding None raises, and ``np.mean([])``
    returns nan with a RuntimeWarning, which then formats as "nan" on a
    dashboard. Both are worse than saying nothing.
    """
    present = [v for v in values if v is not None]
    if not present:
        return None
    return float(np.mean(present))


@dataclass
class AgentInteraction:
    """A single agent interaction for evaluation."""
    interaction_id: str = ""
    agent_type: str = ""              # "researcher", "designer", "simulator"
    query: str = ""
    response: str = ""
    context: List[str] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    timestamp: float = 0.0

    # Quality scores, set by AgentEvaluator._auto_score. None means the
    # score was NOT MEASURED -- there was nothing to measure it from --
    # which is a different thing from a measured 0.0. Each score's real
    # range is documented at the point it is computed; only `relevance`
    # spans 0-1.
    relevance_score: Optional[float] = None
    accuracy_score: Optional[float] = None
    helpfulness_score: Optional[float] = None
    factuality_score: Optional[float] = None

    # Why a score is None, or at a documented floor, naming what was
    # missing. Without this a None on a page is indistinguishable from a
    # bug and a floor is indistinguishable from its nominal meaning.
    scoring_notes: List[str] = field(default_factory=list)

    # Human feedback (if available)
    human_rating: Optional[int] = None  # 1-5
    human_feedback: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()

    @property
    def is_fully_scored(self) -> bool:
        """True only if all four heuristics produced a number.

        A partly-scored interaction must never be averaged into a
        headline figure or exported as training data, because the
        missing scores are the ones nothing could vouch for.
        """
        return all(s is not None for s in (
            self.relevance_score,
            self.accuracy_score,
            self.helpfulness_score,
            self.factuality_score,
        ))

    def mean_score(self) -> Optional[float]:
        """Mean of the four heuristics, or None if any is unmeasured."""
        if not self.is_fully_scored:
            return None
        return float(np.mean([
            self.relevance_score,
            self.accuracy_score,
            self.helpfulness_score,
            self.factuality_score,
        ]))


@dataclass
class AgentEvalReport:
    """Agent evaluation report."""
    timestamp: float = 0.0
    agent_type: str = ""
    interactions_evaluated: int = 0
    # Interactions where at least one heuristic could not be computed.
    # These are excluded from the means they are missing from, so the
    # count has to be visible or the means look better than their basis.
    interactions_unscored: int = 0
    # None = no interaction in the batch yielded this score. An empty
    # batch used to report 0.000 for all four, which reads as a measured
    # collapse in quality rather than as "nothing was evaluated".
    mean_relevance: Optional[float] = None
    mean_accuracy: Optional[float] = None
    mean_helpfulness: Optional[float] = None
    mean_factuality: Optional[float] = None
    mean_latency_ms: Optional[float] = None
    total_tokens: int = 0
    quality_distribution: Dict[str, int] = field(default_factory=dict)
    low_quality_samples: List[str] = field(default_factory=list)
    distillation_candidates: int = 0
    recommendations: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()

    @property
    def overall_quality(self) -> Optional[float]:
        """Overall quality (0-100), or None if any component is unmeasured.

        `scores` was a four-element literal, so `if scores else 0.0`
        could never take its else branch -- an empty batch averaged four
        0.0 defaults and reported 0.0/100, a measured-looking verdict on
        having evaluated nothing. A derived score with an unmeasured
        input is now None.
        """
        scores = [
            self.mean_relevance,
            self.mean_accuracy,
            self.mean_helpfulness,
            self.mean_factuality,
        ]
        if any(s is None for s in scores):
            return None
        return sum(scores) / len(scores) * 100

    @staticmethod
    def _fmt(value: Optional[float], spec: str) -> str:
        """Format a score, or say it was not measured."""
        return "not measured" if value is None else format(value, spec)

    def summary(self) -> str:
        lines = [
            f"Agent Evaluation Report ({self.agent_type})",
            f"=" * 50,
            f"Interactions evaluated: {self.interactions_evaluated}",
            f"Overall quality: {self._fmt(self.overall_quality, '.1f')}"
            + ("/100" if self.overall_quality is not None else ""),
            "",
            "Quality Metrics:",
            f"  Relevance: {self._fmt(self.mean_relevance, '.3f')}",
            f"  Accuracy: {self._fmt(self.mean_accuracy, '.3f')}",
            f"  Helpfulness: {self._fmt(self.mean_helpfulness, '.3f')}",
            f"  Factuality: {self._fmt(self.mean_factuality, '.3f')}",
            "",
            "Performance:",
            f"  Mean latency: {self._fmt(self.mean_latency_ms, '.0f')}"
            + ("ms" if self.mean_latency_ms is not None else ""),
            f"  Total tokens: {self.total_tokens:,}",
            "",
            f"Distillation candidates: {self.distillation_candidates}",
        ]

        if self.interactions_unscored:
            lines.insert(3, (
                f"Partly unscorable: {self.interactions_unscored} of "
                f"{self.interactions_evaluated} "
                "(excluded from the means below)"))

        if self.recommendations:
            lines.append("")
            lines.append("Recommendations:")
            for rec in self.recommendations[:3]:
                lines.append(f"  - {rec}")

        return "\n".join(lines)


class AgentEvaluator:
    """Evaluates AI agent quality for the data flywheel.

    Captures and scores agent interactions to:
    1. Identify high-quality examples for distillation
    2. Track quality trends over time
    3. Generate training data for smaller models
    """

    # Quality thresholds
    HIGH_QUALITY_THRESHOLD = 0.8
    LOW_QUALITY_THRESHOLD = 0.4
    DISTILLATION_THRESHOLD = 0.85

    def __init__(
        self,
        storage_dir: str = "data/agent_interactions",
        model_name: str = "default"
    ) -> None:
        """Initialize the evaluator.

        Args:
            storage_dir: Directory to store interactions
            model_name: Name of the model being evaluated
        """
        self._storage_dir = Path(storage_dir)
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._model_name = model_name

        self._interactions: List[AgentInteraction] = []
        self._load_interactions()

    def capture(
        self,
        query: str,
        response: str,
        agent_type: str = "researcher",
        context: Optional[List[str]] = None,
        tools_used: Optional[List[str]] = None,
        latency_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0
    ) -> AgentInteraction:
        """Capture an agent interaction.

        Args:
            query: User query/prompt
            response: Agent response
            agent_type: Type of agent
            context: Retrieved context documents
            tools_used: Tools called during interaction
            latency_ms: Response latency
            tokens_in: Input tokens
            tokens_out: Output tokens

        Returns:
            Captured interaction
        """
        interaction = AgentInteraction(
            interaction_id=f"{agent_type}_{int(time.time() * 1000)}",
            agent_type=agent_type,
            query=query,
            response=response,
            context=context or [],
            tools_used=tools_used or [],
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

        # Auto-score
        self._auto_score(interaction)

        self._interactions.append(interaction)
        self._save_interaction(interaction)

        return interaction

    def evaluate_batch(
        self,
        interactions: Optional[List[AgentInteraction]] = None,
        agent_type: Optional[str] = None
    ) -> AgentEvalReport:
        """Evaluate a batch of interactions.

        Args:
            interactions: Interactions to evaluate (uses stored if None)
            agent_type: Filter by agent type

        Returns:
            Evaluation report
        """
        t0 = time.time()

        # Get interactions
        if interactions is None:
            interactions = self._interactions

        if agent_type:
            interactions = [i for i in interactions if i.agent_type == agent_type]

        report = AgentEvalReport(
            agent_type=agent_type or "all",
            interactions_evaluated=len(interactions),
        )

        if not interactions:
            return report

        # Aggregate scores
        relevances = []
        accuracies = []
        helpfulness_scores = []
        factualities = []
        latencies = []
        total_tokens = 0
        quality_counts = {"high": 0, "medium": 0, "low": 0, "unscored": 0}
        distillation_candidates = []
        low_quality_ids = []

        unscored = 0

        for inter in interactions:
            relevances.append(inter.relevance_score)
            accuracies.append(inter.accuracy_score)
            helpfulness_scores.append(inter.helpfulness_score)
            factualities.append(inter.factuality_score)
            latencies.append(inter.latency_ms)
            total_tokens += inter.tokens_in + inter.tokens_out

            # Classify quality. An interaction missing any score cannot
            # be placed in a quality band at all -- and must NOT fall
            # into "low" either, because that would be a verdict we did
            # not measure.
            avg_score = inter.mean_score()
            if avg_score is None:
                unscored += 1
                quality_counts["unscored"] += 1
            elif avg_score >= self.HIGH_QUALITY_THRESHOLD:
                quality_counts["high"] += 1
                if avg_score >= self.DISTILLATION_THRESHOLD:
                    distillation_candidates.append(inter)
            elif avg_score >= self.LOW_QUALITY_THRESHOLD:
                quality_counts["medium"] += 1
            else:
                quality_counts["low"] += 1
                low_quality_ids.append(inter.interaction_id)

        report.interactions_unscored = unscored
        report.mean_relevance = _mean_or_none(relevances)
        report.mean_accuracy = _mean_or_none(accuracies)
        report.mean_helpfulness = _mean_or_none(helpfulness_scores)
        report.mean_factuality = _mean_or_none(factualities)
        report.mean_latency_ms = _mean_or_none(latencies)
        report.total_tokens = total_tokens
        report.quality_distribution = quality_counts
        report.low_quality_samples = low_quality_ids[:10]
        report.distillation_candidates = len(distillation_candidates)

        # Generate recommendations
        report.recommendations = self._generate_recommendations(report)

        report.elapsed_sec = time.time() - t0

        # Export distillation candidates
        if distillation_candidates:
            self._export_distillation_data(distillation_candidates)

        return report

    def add_human_feedback(
        self,
        interaction_id: str,
        rating: int,
        feedback: str = ""
    ) -> bool:
        """Add human feedback to an interaction.

        Args:
            interaction_id: ID of interaction
            rating: Human rating (1-5)
            feedback: Optional text feedback

        Returns:
            True if feedback was added
        """
        for inter in self._interactions:
            if inter.interaction_id == interaction_id:
                inter.human_rating = rating
                inter.human_feedback = feedback
                self._save_interaction(inter)
                return True
        return False

    def get_distillation_data(
        self,
        min_quality: float = 0.85,
        limit: int = 1000
    ) -> List[Dict]:
        """Get high-quality interactions for model distillation.

        Args:
            min_quality: Minimum average quality score
            limit: Maximum number of samples

        Returns:
            List of training examples
        """
        examples = []

        for inter in self._interactions:
            # An interaction we could not fully score is not a
            # high-quality example; it is an unknown one. Including it
            # would put unvouched-for text into training data, and with
            # min_quality=0.0 every unknown would have qualified.
            avg_score = inter.mean_score()
            if avg_score is None:
                continue

            if avg_score >= min_quality:
                examples.append({
                    "query": inter.query,
                    "response": inter.response,
                    "context": inter.context,
                    "agent_type": inter.agent_type,
                    "quality_score": avg_score,
                })

                if len(examples) >= limit:
                    break

        return examples

    # ── Auto-Scoring ────────────────────────────────────────────────────

    # A citation has a SHAPE. The old check was
    #   any(m in response for m in ["pmid", "doi:", "et al", "[", "]"])
    # which accepted a lone square bracket as a reference, so the
    # measured 11-character string "zzz qqq [ 7" scored factuality 1.00:
    # 0.5 floor + 0.3 for the "[" + 0.2 for the "7".
    _CITATION = re.compile(
        r"\[[^\[\]]+\]"        # a bracketed reference with content: [1], [PMID:12345]
        r"|pmid[:\s]*\d"       # PMID:12345
        r"|doi:\s*10\.\d"      # doi:10.1038/...
        r"|\bet al\b",
        re.IGNORECASE,
    )

    # Uncertainty markers. The score below subtracts 0.15 each, so with
    # five markers the arithmetic minimum is 0.25 -- the range is
    # discrete and is 0.25-1.00, not 0-1.
    _UNCERTAINTY_MARKERS = (
        "i'm not sure", "i think", "possibly", "maybe", "might be",
    )

    def _auto_score(self, interaction: AgentInteraction) -> None:
        """Auto-score an interaction using surface heuristics.

        These are SURFACE features -- word overlap, hedging words, length,
        citation shape. None of them reads the response for truth, so a
        high score means "looks like a sourced, on-topic answer", never
        "is correct". Where a feature cannot be computed at all the score
        is left None and the reason is recorded in `scoring_notes`.
        """
        query = interaction.query.lower()
        response = interaction.response.lower()
        notes: List[str] = []
        has_response = bool(response.strip())

        # ── Relevance: fraction of the query's terms the response echoes.
        #
        # Was `min(1.0, term_overlap * 2 + 0.3)`, which failed to be a
        # measurement at BOTH ends of its range:
        #
        #  * the +0.3 floor made zero unreachable. Measured: a response
        #    sharing no word with the query scored 0.300, and so did the
        #    empty string. `assert interaction.relevance_score > 0` in
        #    tests/test_eval_flywheel.py was therefore true for every
        #    input that exists.
        #  * the x2 gain saturated at an overlap of 0.35. Measured over a
        #    10-term query: overlaps 0.4, 0.5, ... 1.0 all printed 1.000,
        #    so the top of the range was not a measurement either.
        #
        # The score is now the overlap itself, so 0.0 and 1.0 are both
        # reachable and both mean what they say. There is no min(): the
        # ratio cannot exceed 1, and a clamp that can never bind is one
        # more number that is a property of the code.
        #
        # Cost to a genuine answer: the demo's AR response
        # (cognisom/examples/demo_flywheel.py) shares 6 of its query's 9
        # terms, so it moves 1.000 -> 0.667. Three of the 6 are stopwords
        # ("the", "is", "in"), which is why 0.667 is the fairer figure.
        query_terms = set(query.split())
        response_terms = set(response.split())
        if not query_terms:
            # Was `/ max(len(query_terms), 1)`, which printed an
            # undefined ratio as 0.0 and then as 0.300. With no query
            # there is nothing for the response to be relevant to.
            interaction.relevance_score = None
            notes.append(
                "relevance: not measured, the query has no terms to match")
        else:
            interaction.relevance_score = (
                len(query_terms & response_terms) / len(query_terms))

        # ── Accuracy: a hedging penalty, and nothing else.
        #
        # It cannot see whether the response is true, so an answer that
        # asserts nothing scores the top of the range. Measured: the
        # empty string scored 1.0, and so did "zzz qqq [ 7". An empty
        # response is now unscored rather than maximally accurate.
        #
        # Range: 0.25-1.00 in steps of 0.15 (six values), because there
        # are five markers. The old max(0.3, ...) clipped the one
        # five-marker case to 0.3 and so misreported its own arithmetic;
        # the clamp is now the true lower bound of the expression.
        if not has_response:
            interaction.accuracy_score = None
            notes.append(
                "accuracy: not measured, the response is empty so it "
                "makes no claim to hedge")
        else:
            uncertainty_count = sum(
                1 for m in self._UNCERTAINTY_MARKERS if m in response)
            interaction.accuracy_score = max(
                0.0, 1.0 - uncertainty_count * 0.15)

        # ── Helpfulness: length and structure.
        #
        # Computed for every response, including the empty one: zero
        # helpfulness for an empty answer is a correct measurement, not
        # an absence, and it is the LEAST favourable value in the range,
        # so it is not the defect this file is closing. Length saturates
        # at 500 characters, i.e. a 500- and a 5000-character answer both
        # take the full 0.6.
        response_len = len(response)
        has_structure = any(c in response for c in ["1.", "- ", "* ", "\n\n"])
        helpfulness = min(1.0, response_len / 500) * 0.6
        if has_structure:
            helpfulness += 0.3
        if len(interaction.context) > 0:
            helpfulness += 0.1
        interaction.helpfulness_score = min(1.0, helpfulness)

        # ── Factuality: citation shape and the presence of a figure.
        #
        # 0.5 is a DELIBERATE FLOOR and it means "nothing here either
        # cites or quantifies", not "half true" -- this heuristic cannot
        # tell a true uncited claim from a false one. The floor is kept
        # so that a genuine sourced answer still scores exactly 1.000 as
        # before, and `scoring_notes` says when a score is sitting on it.
        # Range: 0.5-1.0 over four values {0.5, 0.7, 0.8, 1.0}.
        #
        # The 0.2 "has a figure" credit is NOT independent of the 0.3
        # citation credit: in the demo's AR answer the only digits in the
        # response are the ones inside [PMID:12345]. Keeping that
        # double-count is what holds a real answer at 1.000; it is noted
        # here rather than hidden.
        if not has_response:
            interaction.factuality_score = None
            notes.append(
                "factuality: not measured, the response is empty so "
                "there is nothing to be sourced")
        else:
            has_citation = bool(self._CITATION.search(response))
            has_numbers = any(c.isdigit() for c in response)
            score = 0.5
            if has_citation:
                score += 0.3
            if has_numbers:
                score += 0.2
            interaction.factuality_score = score
            if not has_citation:
                notes.append(
                    "factuality: no citation of any recognised shape "
                    "(bracketed reference, PMID, DOI, 'et al'); the "
                    "score is on its 0.5 unsourced floor")

        interaction.scoring_notes = notes

    # ── Storage ─────────────────────────────────────────────────────────

    def _load_interactions(self) -> None:
        """Load stored interactions."""
        interactions_file = self._storage_dir / f"{self._model_name}_interactions.jsonl"
        if interactions_file.exists():
            try:
                with open(interactions_file) as f:
                    for line in f:
                        data = json.loads(line)
                        inter = AgentInteraction(**data)
                        self._interactions.append(inter)
                log.info("Loaded %d interactions", len(self._interactions))
            except Exception as e:
                log.warning("Failed to load interactions: %s", e)

    def _save_interaction(self, interaction: AgentInteraction) -> None:
        """Save interaction to storage."""
        interactions_file = self._storage_dir / f"{self._model_name}_interactions.jsonl"
        with open(interactions_file, "a") as f:
            data = {
                "interaction_id": interaction.interaction_id,
                "agent_type": interaction.agent_type,
                "query": interaction.query,
                "response": interaction.response,
                "context": interaction.context,
                "tools_used": interaction.tools_used,
                "latency_ms": interaction.latency_ms,
                "tokens_in": interaction.tokens_in,
                "tokens_out": interaction.tokens_out,
                "timestamp": interaction.timestamp,
                "relevance_score": interaction.relevance_score,
                "accuracy_score": interaction.accuracy_score,
                "helpfulness_score": interaction.helpfulness_score,
                "factuality_score": interaction.factuality_score,
                "scoring_notes": interaction.scoring_notes,
                "human_rating": interaction.human_rating,
                "human_feedback": interaction.human_feedback,
            }
            f.write(json.dumps(data) + "\n")

    def _export_distillation_data(
        self,
        candidates: List[AgentInteraction]
    ) -> None:
        """Export distillation training data."""
        export_file = self._storage_dir / f"{self._model_name}_distillation.jsonl"

        with open(export_file, "w") as f:
            for inter in candidates:
                example = {
                    "messages": [
                        {"role": "user", "content": inter.query},
                        {"role": "assistant", "content": inter.response},
                    ],
                    "context": inter.context,
                    "agent_type": inter.agent_type,
                }
                f.write(json.dumps(example) + "\n")

        log.info("Exported %d distillation examples to %s", len(candidates), export_file)

    def _generate_recommendations(self, report: AgentEvalReport) -> List[str]:
        """Generate recommendations."""
        recommendations = []

        # An unmeasured mean is not a low one: `None < 0.7` raises on
        # py3, and treating None as low would recommend fixing the agent
        # when what failed was the measurement.
        if report.interactions_unscored:
            recommendations.append(
                f"{report.interactions_unscored} interaction(s) could not be "
                "fully scored - check the captured query/response pairs "
                "before reading the means"
            )

        # 0.2, not the 0.7 that stood here, because relevance is no
        # longer put through `overlap * 2 + 0.3`. On the old scale 0.7
        # was reached at an overlap of exactly 0.2, so 0.2 preserves what
        # this trigger MEANT -- "fewer than a fifth of the query's terms
        # come back" -- instead of its numeral. Keeping 0.7 would have
        # fired on the demo's own best answer, which measures 0.667.
        if report.mean_relevance is not None and report.mean_relevance < 0.2:
            recommendations.append(
                "Improve query understanding - consider fine-tuning on domain queries"
            )

        # Factuality takes four values, {0.5, 0.7, 0.8, 1.0}, and the two
        # at or above 0.8 are exactly the ones carrying the 0.3 citation
        # credit. So 0.8 is "on average, not cited", which is what the
        # recommendation says. The old 0.7 with a strict < could not fire
        # on an uncited answer that merely contained a digit: that scores
        # 0.5 + 0.2 = 0.7 exactly.
        if report.mean_factuality is not None and report.mean_factuality < 0.8:
            recommendations.append(
                "Increase citation usage - integrate RAG more tightly"
            )

        if report.mean_latency_ms is not None and report.mean_latency_ms > 5000:
            recommendations.append(
                f"High latency ({report.mean_latency_ms:.0f}ms) - "
                "consider smaller model or caching"
            )

        if report.quality_distribution.get("low", 0) > report.interactions_evaluated * 0.2:
            recommendations.append(
                "High proportion of low-quality responses - review prompts"
            )

        if report.distillation_candidates > 100:
            recommendations.append(
                f"{report.distillation_candidates} high-quality examples ready for distillation"
            )

        return recommendations
