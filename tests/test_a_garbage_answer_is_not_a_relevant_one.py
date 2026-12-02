"""The agent auto-scorer could not report an irrelevant answer.

`AgentEvaluator._auto_score` in cognisom/eval/agent_eval.py scores every
captured agent interaction on four heuristics. Measured before the fix,
with the query "What is the role of AR in prostate cancer?":

    response "zzz qqq [ 7"   -> relevance 0.300  accuracy 1.000
                                helpfulness 0.013  factuality 1.000
    response ""              -> relevance 0.300  accuracy 1.000
                                helpfulness 0.000  factuality 0.500
    query "", response ""    -> relevance 0.300  accuracy 1.000
                                helpfulness 0.000  factuality 0.500

Eleven characters of noise took the top of two of the four ranges, and
the empty string took the top of one of them. Three separate faults:

* RELEVANCE was `min(1.0, term_overlap * 2 + 0.3)`. The +0.3 made zero
  unreachable, so `assert interaction.relevance_score > 0` -- which is
  what tests/test_eval_flywheel.py asserts after a capture -- was true
  for every input that exists, the empty string included. And the x2
  gain saturated at an overlap of 0.35: measured on a ten-term query,
  overlaps 0.4 through 1.0 all printed 1.000. Only about a third of the
  input domain reached a value that distinguished anything.
* the overlap itself was `/ max(len(query_terms), 1)`, so a query with
  no terms -- nothing for the response to be relevant TO -- printed an
  undefined ratio as 0.0, and then as 0.300.
* ACCURACY is a hedging penalty and nothing more, so a response that
  asserts nothing cannot hedge and took 1.000. FACTUALITY accepted a
  lone "[" as a citation (`any(m in response for m in [..., "[", "]"])`)
  and any digit anywhere as quantitative support, which is the whole of
  why "zzz qqq [ 7" scored 1.000.

What reached a user: cognisom/dashboard/_pages/17_flywheel_monitor.py,
tab "Agent Metrics", renders Relevance/Helpfulness/Factuality after each
capture and Overall Quality for a batch. An empty batch reported
0.0/100 -- `sum(scores) / len(scores)` over four 0.0 defaults, with an
`if scores else 0.0` branch that a four-element list literal could never
take. The same scores decide `get_distillation_data`, i.e. which text
becomes fine-tuning data.

These tests capture into tmp_path. No network, no GPU, no model.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cognisom.eval.agent_eval import AgentEvalReport, AgentEvaluator

GOOD_QUERY = "What is the role of AR in prostate cancer?"
# The demo's own best answer, from cognisom/examples/demo_flywheel.py.
GOOD_RESPONSE = (
    "The androgen receptor (AR) is a nuclear receptor that plays a "
    "central role in prostate cancer [PMID:12345]. In normal prostate, "
    "AR regulates growth and differentiation. In cancer, AR signaling "
    "becomes dysregulated, driving proliferation even at low androgen levels."
)
GARBAGE = "zzz qqq [ 7"


# ── the rules this file removes, reconstructed ───────────────────────

def _old_relevance(query: str, response: str) -> float:
    query_terms = set(query.lower().split())
    response_terms = set(response.lower().split())
    overlap = len(query_terms & response_terms) / max(len(query_terms), 1)
    return min(1.0, overlap * 2 + 0.3)


def _old_accuracy(response: str) -> float:
    markers = ["i'm not sure", "i think", "possibly", "maybe", "might be"]
    n = sum(1 for m in markers if m in response.lower())
    return max(0.3, 1.0 - n * 0.15)


def _old_factuality(response: str) -> float:
    r = response.lower()
    cited = any(m in r for m in ["pmid", "doi:", "et al", "[", "]"])
    numeric = any(c.isdigit() for c in r)
    score = 0.5
    if cited:
        score += 0.3
    if numeric:
        score += 0.2
    return score


def _old_overall_quality(means) -> float:
    return sum(means) / len(means) * 100


@pytest.fixture()
def ev(tmp_path):
    return AgentEvaluator(storage_dir=str(tmp_path))


def _function_named(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _module_source():
    return (Path(__file__).resolve().parents[1]
            / "cognisom/eval/agent_eval.py").read_text()


def _max_of_len_calls(fn_node):
    """Every `max(len(...), ...)` in a function, found through the AST."""
    return [
        node for node in ast.walk(fn_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "max"
        and node.args
        and isinstance(node.args[0], ast.Call)
        and isinstance(node.args[0].func, ast.Name)
        and node.args[0].func.id == "len"
    ]


# ── relevance: zero is reachable, and the range is not a plateau ─────

def test_a_response_sharing_no_word_with_the_query_now_scores_zero(ev):
    i = ev.capture(query=GOOD_QUERY, response=GARBAGE)

    assert i.relevance_score == 0.0


def test_the_old_rule_put_that_at_its_three_tenths_floor():
    """What the number used to be, so the fix has teeth."""
    assert _old_relevance(GOOD_QUERY, GARBAGE) == 0.3
    assert _old_relevance(GOOD_QUERY, "") == 0.3
    assert _old_relevance("", "") == 0.3


def test_relevance_above_zero_is_now_a_falsifiable_claim(ev):
    """tests/test_eval_flywheel.py asserts `relevance_score > 0` after a
    capture. That assertion passed for every possible input, so it
    tested nothing. It now has an input that breaks it."""
    assert ev.capture(query=GOOD_QUERY, response=GARBAGE).relevance_score == 0.0
    assert ev.capture(query=GOOD_QUERY,
                      response=GOOD_RESPONSE).relevance_score > 0


def test_the_whole_overlap_range_maps_to_distinct_scores(ev):
    """Measured: the old rule printed 1.000 for every overlap at or
    above 0.35, so 0.4, 0.7 and 1.0 were one value."""
    terms = list("abcdefghij")
    query = " ".join(terms)

    scores = [ev.capture(query=query, response=" ".join(terms[:k])).relevance_score
              for k in range(11)]

    assert scores == [pytest.approx(k / 10) for k in range(11)]
    assert len(set(scores)) == 11, "no plateau at the top of the range"

    old = [_old_relevance(query, " ".join(terms[:k])) for k in range(11)]
    assert old[4:] == [1.0] * 7, "7 of 11 overlaps shared one score"


def test_a_query_with_no_terms_has_no_relevance_to_measure(ev):
    i = ev.capture(query="", response=GOOD_RESPONSE)

    assert i.relevance_score is None
    assert any("query has no terms" in n for n in i.scoring_notes)


def test_the_old_rule_printed_that_undefined_overlap_as_a_number():
    assert _old_relevance("", GOOD_RESPONSE) == 0.3


def test_the_measurement_behind_a_real_answer_did_not_move(ev):
    """The fix changed the MAP, not the measurement. The demo's AR
    answer shares 6 of its query's 9 terms before and after; what
    changed is that 6/9 is now reported as 0.667 instead of being put
    through `x 2 + 0.3` and clipped to 1.000. Three of the six shared
    terms are "the", "is" and "in"."""
    shared = set(GOOD_QUERY.lower().split()) & set(GOOD_RESPONSE.lower().split())
    assert len(shared) == 6 and len(set(GOOD_QUERY.lower().split())) == 9

    i = ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)

    assert i.relevance_score == pytest.approx(6 / 9)
    assert _old_relevance(GOOD_QUERY, GOOD_RESPONSE) == 1.0


def test_an_answer_that_echoes_every_query_term_still_scores_one(ev):
    i = ev.capture(query="androgen receptor", response="androgen receptor [1]")

    assert i.relevance_score == 1.0


def test_no_max_len_one_guard_survives_in_the_scorer():
    """`/ max(len(query_terms), 1)` turned an undefined ratio into 0.0.

    Matched through the AST, not as text: the scorer carries a comment
    quoting the idiom it replaced, and a substring guard would be
    satisfied -- or tripped -- by that prose. ast sees expressions only.
    """
    tree = ast.parse(_module_source())

    scorer = _function_named(tree, "_auto_score")
    assert scorer is not None, "the scorer was renamed; update this guard"

    assert _max_of_len_calls(scorer) == [], (
        "a length is still being floored at 1, so an undefined ratio can "
        "be printed as a number")


def test_that_ast_guard_catches_the_line_it_replaced():
    """Teeth for the guard above, and proof it ignores prose: the old
    line is detected, and the same text inside a comment is not."""
    old = ast.parse(
        "def f():\n"
        "    term_overlap = len(q & r) / max(len(q), 1)\n")
    commented = ast.parse(
        "def f():\n"
        "    # was: len(q & r) / max(len(q), 1)\n"
        "    term_overlap = len(q & r) / len(q)\n")

    assert len(_max_of_len_calls(_function_named(old, "f"))) == 1
    assert _max_of_len_calls(_function_named(commented, "f")) == []


# ── accuracy: an answer that asserts nothing is not accurate ─────────

def test_an_empty_response_is_not_maximally_accurate(ev):
    i = ev.capture(query=GOOD_QUERY, response="")

    assert i.accuracy_score is None
    assert any("response is empty" in n for n in i.scoring_notes)


def test_the_old_rule_called_the_empty_string_perfectly_accurate():
    assert _old_accuracy("") == 1.0
    assert _old_accuracy(GARBAGE) == 1.0


def test_a_hedged_answer_is_scored_exactly_as_before(ev):
    """Two markers, measured: 1.0 - 2 x 0.15 = 0.7, unchanged."""
    hedged = "I think this is possibly the androgen receptor."

    i = ev.capture(query=GOOD_QUERY, response=hedged)

    assert i.accuracy_score == pytest.approx(0.7)
    assert _old_accuracy(hedged) == pytest.approx(0.7)


def test_an_unhedged_answer_keeps_the_top_of_the_range(ev):
    assert ev.capture(query=GOOD_QUERY,
                      response=GOOD_RESPONSE).accuracy_score == 1.0


# ── factuality: a bracket is not a citation ──────────────────────────

def test_a_lone_bracket_and_a_stray_digit_are_not_a_citation(ev):
    i = ev.capture(query=GOOD_QUERY, response=GARBAGE)

    assert i.factuality_score == pytest.approx(0.7), (
        "0.5 unsourced floor + 0.2 for the digit; the 0.3 citation "
        "credit is gone")
    assert any("no citation" in n for n in i.scoring_notes)


def test_the_old_rule_scored_that_garbage_perfectly_factual():
    assert _old_factuality(GARBAGE) == 1.0


def test_a_real_citation_still_earns_the_same_score(ev):
    """The three demo answers measured 1.000, 1.000 and 0.500 before the
    fix and measure the same after it."""
    i = ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)

    assert i.factuality_score == 1.0
    assert _old_factuality(GOOD_RESPONSE) == 1.0


@pytest.mark.parametrize("cited", [
    "see [12] for the assay",
    "reported in [PMID:12345]",
    "Balbas et al. 2013 measured it",
    "doi:10.1038/nature12345",
])
def test_each_recognised_citation_shape_earns_the_credit(ev, cited):
    i = ev.capture(query="assay", response=cited)

    assert i.factuality_score >= 0.8
    assert not any("no citation" in n for n in i.scoring_notes)


def test_an_empty_response_has_no_factuality_to_measure(ev):
    assert ev.capture(query=GOOD_QUERY, response="").factuality_score is None


def test_an_uncited_answer_says_it_is_sitting_on_the_floor(ev):
    """0.5 is a deliberate floor meaning "neither cites nor quantifies",
    not "half true". It is kept so a genuine sourced answer still scores
    exactly 1.000, so a caller needs to be able to tell the two apart."""
    uncited = ("The Warburg effect describes a preference for glycolysis "
               "over oxidative phosphorylation.")

    i = ev.capture(query="Explain the Warburg effect", response=uncited)

    assert i.factuality_score == 0.5
    assert any("0.5 unsourced floor" in n for n in i.scoring_notes)


# ── an unscorable interaction is unknown, not good and not bad ───────

def test_an_interaction_missing_a_score_has_no_mean(ev):
    i = ev.capture(query="", response="")

    assert i.is_fully_scored is False
    assert i.mean_score() is None


def test_an_unscorable_interaction_never_becomes_training_data(ev):
    """`get_distillation_data(min_quality=0.0)` exports everything that
    scores at or above zero. An unknown score must not clear that bar:
    the text would go into fine-tuning data unvouched for."""
    ev.capture(query="", response="")

    assert ev.get_distillation_data(min_quality=0.0) == []


def test_a_genuine_interaction_is_still_exported(ev):
    ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)

    assert len(ev.get_distillation_data(min_quality=0.0)) == 1


def test_an_unscorable_interaction_is_not_filed_as_low_quality(ev):
    ev.capture(query="", response="")

    report = ev.evaluate_batch()

    assert report.quality_distribution["low"] == 0
    assert report.quality_distribution["unscored"] == 1
    assert report.low_quality_samples == []


def test_the_batch_says_how_many_it_could_not_score(ev):
    ev.capture(query="", response="")
    ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)

    report = ev.evaluate_batch()

    assert report.interactions_evaluated == 2
    assert report.interactions_unscored == 1
    assert "Partly unscorable: 1 of 2" in report.summary()


def test_a_mean_with_nothing_to_average_is_not_zero(ev):
    """Measured: an empty batch reported Relevance 0.000 and Overall
    quality 0.0/100 -- a verdict on having evaluated nothing."""
    report = ev.evaluate_batch()

    assert report.interactions_evaluated == 0
    assert report.mean_relevance is None
    assert report.mean_factuality is None
    assert report.overall_quality is None


def test_the_old_report_scored_an_empty_batch_zero_out_of_a_hundred():
    assert _old_overall_quality([0.0, 0.0, 0.0, 0.0]) == 0.0


def test_a_summary_with_unmeasured_scores_formats_without_raising(ev):
    """Three of the four lines say so; helpfulness stays 0.000 because
    zero helpfulness from an empty answer is a real measurement and is
    the LEAST favourable value in its range, not an absence."""
    ev.capture(query="", response="")

    text = ev.evaluate_batch().summary()

    assert "Relevance: not measured" in text
    assert "Accuracy: not measured" in text
    assert "Factuality: not measured" in text
    assert "Helpfulness: 0.000" in text
    assert "Overall quality: not measured" in text
    assert "nan" not in text


def test_a_real_batch_is_summarised_as_a_number(ev):
    ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)

    report = ev.evaluate_batch()

    assert report.overall_quality is not None
    assert report.interactions_unscored == 0
    assert "not measured" not in report.summary()


def test_a_recommendation_is_not_triggered_by_an_unmeasured_mean(ev):
    """`report.mean_relevance < 0.7` raises on None, and treating None as
    low would recommend retraining the agent when what failed was the
    measurement."""
    ev.capture(query="", response="")

    recs = ev.evaluate_batch().recommendations

    assert any("could not be fully scored" in r for r in recs)
    assert not any("fine-tuning on domain queries" in r for r in recs)


def test_the_relevance_recommendation_keeps_the_meaning_of_its_threshold(ev):
    """It fired below 0.7 on a scale where 0.7 was reached at an overlap
    of 0.2, so the trigger meant "fewer than a fifth of the query's
    terms come back". Pinned at 0.2 beside that claim; left at 0.7 it
    would fire on the demo's own best answer, which measures 0.667."""
    assert _old_relevance("a b c d e", "a") == pytest.approx(0.7)

    ev.capture(query=GOOD_QUERY, response=GOOD_RESPONSE)
    good = ev.evaluate_batch()
    assert good.mean_relevance == pytest.approx(6 / 9)
    assert not any("fine-tuning on domain queries" in r
                   for r in good.recommendations)

    ev.capture(query=GOOD_QUERY, response=GARBAGE)
    mixed = ev.evaluate_batch()
    assert mixed.mean_relevance == pytest.approx(6 / 18)


# ── the page that renders these numbers ──────────────────────────────

PAGE = Path(__file__).resolve().parents[1] / (
    "cognisom/dashboard/_pages/17_flywheel_monitor.py")

_SCORE_FLOAT_SPEC = (
    r"\{[^{}]*(?:relevance_score|accuracy_score|helpfulness_score"
    r"|factuality_score|mean_relevance|mean_helpfulness"
    r"|overall_quality)[^{}]*:\.\d+f\}")


def test_the_page_does_not_format_a_score_with_a_float_spec():
    """Targets the CONSTRUCT -- an f-string field holding a score name
    and a .Nf spec -- not the characters ".2f", which this page still
    uses legitimately for A/B test values and feedback ratings, and
    which appears in the page's own comment about the defect."""
    import re

    offenders = re.findall(_SCORE_FLOAT_SPEC, PAGE.read_text())

    assert offenders == [], f"a score is still formatted directly: {offenders}"


def test_that_page_guard_catches_the_lines_it_replaced():
    """The guard must have teeth: these are the page's own former lines,
    verbatim, and three of the five mock `:.2f` uses that must stay."""
    import re

    removed = [
        'st.metric("Relevance", f"{interaction.relevance_score:.2f}")',
        'st.metric("Factuality", f"{interaction.factuality_score:.2f}")',
        'st.metric("Overall Quality", f"{report.overall_quality:.1f}/100")',
        'st.metric("Mean Relevance", f"{report.mean_relevance:.2f}")',
    ]
    kept = [
        'st.metric("Control", f"{test[\'control_value\']:.2f}")',
        'st.metric("p-value", f"{test[\'significance\']:.3f}")',
        'st.metric("Avg Rating", f"{summary.average_rating:.1f}/5")',
    ]

    assert all(re.search(_SCORE_FLOAT_SPEC, line) for line in removed)
    assert not any(re.search(_SCORE_FLOAT_SPEC, line) for line in kept)


def test_the_page_formatter_renders_an_unmeasured_score_as_words():
    """Executes the page's own helper. The page cannot be imported --
    importing it runs Streamlit and an auth gate -- so the one function
    is lifted out of the parsed module and run."""
    tree = ast.parse(PAGE.read_text())
    fn = _function_named(tree, "fmt_score")
    assert fn is not None, "the page lost its formatter"

    namespace: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PAGE), "exec"),
         namespace)
    fmt_score = namespace["fmt_score"]

    assert fmt_score(None) == "not measured"
    assert fmt_score(0.0) == "0.00"
    assert fmt_score(2 / 3) == "0.67"
    assert fmt_score(67.4, ".1f", "/100") == "67.4/100"


def test_the_page_shows_why_a_score_is_missing():
    src = PAGE.read_text()

    assert "scoring_notes" in src, (
        "a bare 'not measured' on four metrics does not say which input "
        "was missing")


def test_the_page_shows_the_unscored_count():
    assert "interactions_unscored" in PAGE.read_text()


def test_the_report_formatter_is_the_one_in_the_module():
    """The engine-side summary had the same four .3f specs."""
    assert AgentEvalReport._fmt(None, ".3f") == "not measured"
    assert AgentEvalReport._fmt(0.6666666, ".3f") == "0.667"
