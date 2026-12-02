"""Two ranking metrics that scored their best on their worst input.

Both live in cognisom/eval/metrics.py and both are read out loud by
``DrugEvalReport.summary()`` as "NDCG@10:" and "Concordance index:".

``concordance_index`` -- a tie was counted as a correct call
------------------------------------------------------------
The pair loop asked two questions in sequence::

    if (y_pred[i] > y_pred[j]) == (y_true[i] > y_true[j]):
        concordant += 1
    elif (y_pred[i] < y_pred[j]) == (y_true[i] < y_true[j]):
        concordant += 1
    else:
        discordant += 1

For a pair the prediction cannot separate, the first test is
``False == True`` and the second is ``False == False`` -- which is True,
so the pair was scored CONCORDANT. Two consequences:

* the ``discordant`` branch is unreachable for a whole class of input.
  Feed any prediction whose values are all equal and it is never entered.
* the ``tied`` counter that should have absorbed those pairs was
  write-only: incremented, read by nothing, and in the wrong branch
  anyway -- it counted ties in y_TRUE, not ties in y_pred.

Measured before the fix, y_true = 1..6:

    constant prediction [1.0] * 6   -> 1.000   (zero information)
    half-tied   [1, 1, 1, 2, 2, 2]  -> 1.000
    perfect ranking                 -> 1.000
    reversed ranking                -> 0.000

A perfect ranking and a ranking carrying no information at all were the
same number, so the metric looked correct until a tie arrived. Separately,
fewer than two samples -- and every true value identical -- returned 0.5,
reporting "performed like chance" for a comparison that never happened.

``ndcg_score`` -- the normalisation inverted for the sign it is fed
-------------------------------------------------------------------
The degenerate-denominator guard tested the ideal DCG for equality with
zero, so a NEGATIVE ideal went straight to the division. NDCG is a ratio
of gain sums and needs non-negative relevance; with every relevance
negative, a worse ranking yields a more negative numerator and the ratio
climbs above 1.

Its only caller, cognisom/eval/drug_response_eval.py (``_evaluate_ranking``,
around line 350), does exactly that: ``actual_scores = -actual_ic50``.
Measured through that caller on four drugs at 10/100/1000/10000 uM:

    perfect ranking        -> ndcg_10 = 1.000, c_index = 1.000
    WORST ranking          -> ndcg_10 = 2.190, c_index = 0.000
    constant prediction    -> ndcg_10 = 1.000, c_index = 1.000

So the model that calls the weakest drug the strongest scored 2.190 on a
metric documented as "0 to 1, higher is better" -- better than perfect --
and the model that predicts one number for every drug scored a flawless
1.000 twice. Negating is the wrong way to say "lower is better" for
relevance; it is fine for y_pred, which is only used to order.

What reaches a user: ``summary()`` prints both numbers with ``:.3f`` into
a drug-ranking report. Nothing clamps them.

These tests call the functions directly plus one unbound method of the
evaluator. No I/O, no network, no GPU.
"""
from __future__ import annotations

import ast
import inspect
import pathlib

import numpy as np
import pytest

from cognisom.eval.metrics import concordance_index, ndcg_score


# ── the rules this file removes, reconstructed so the fix has teeth ───

def _old_c_index(y_true, y_pred):
    """Verbatim, plus the counters, so the dead branch is visible.

    Returns (score, concordant, discordant, tied).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n < 2:
        return 0.5, 0, 0, 0

    concordant = discordant = tied = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:
                if (y_pred[i] > y_pred[j]) == (y_true[i] > y_true[j]):
                    concordant += 1
                elif (y_pred[i] < y_pred[j]) == (y_true[i] < y_true[j]):
                    concordant += 1
                else:
                    discordant += 1
            else:
                tied += 1

    total = concordant + discordant
    if total == 0:
        return 0.5, concordant, discordant, tied
    return concordant / total, concordant, discordant, tied


def _old_ndcg(y_true, y_pred, k=None):
    """Verbatim, including the equality test on the ideal DCG."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred)

    true_at_pred_order = y_true[np.argsort(-y_pred)]
    true_at_ideal_order = y_true[np.argsort(-y_true)]
    if k is not None:
        true_at_pred_order = true_at_pred_order[:k]
        true_at_ideal_order = true_at_ideal_order[:k]

    def dcg(relevances):
        positions = np.arange(1, len(relevances) + 1)
        return np.sum(relevances / np.log2(positions + 1))

    dcg_pred = dcg(true_at_pred_order)
    dcg_ideal = dcg(true_at_ideal_order)
    if dcg_ideal == 0:
        return 0.0
    return float(dcg_pred / dcg_ideal)


RANKED = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


# ═══ concordance_index: no information is not perfect concordance ═════

def test_a_constant_prediction_now_scores_no_information():
    """Every comparable pair is a coin flip, so the score is 0.5."""
    assert concordance_index(RANKED, [1.0] * 6) == 0.5


def test_the_value_of_a_constant_prediction_does_not_depend_on_the_constant():
    assert concordance_index(RANKED, [0.0] * 6) == 0.5
    assert concordance_index(RANKED, [-7.5] * 6) == 0.5


def test_the_old_rule_called_a_constant_prediction_perfect():
    score, _c, _d, _t = _old_c_index(RANKED, [1.0] * 6)

    assert score == 1.0, "zero information used to score a perfect 1.000"


def test_the_old_rule_never_entered_its_discordant_branch_on_a_tie():
    """The dead branch, demonstrated rather than asserted."""
    _score, concordant, discordant, tied = _old_c_index(RANKED, [1.0] * 6)

    assert discordant == 0, "unreachable for an all-tied prediction"
    assert concordant == 15, "all 15 pairs were scored as correct calls"
    assert tied == 0, (
        "the counter meant to absorb them stayed at zero: it counted ties "
        "in y_true, and nothing ever read it")


def test_a_tie_is_now_counted_as_a_tie_and_not_as_a_correct_call():
    """Half the pairs separable, half tied, scored pair by pair.

    y_pred = [1, 1, 1, 2, 2, 2] against y_true = 1..6 gives 15 comparable
    pairs: 9 cross-block pairs ordered correctly, 6 within-block pairs the
    prediction cannot separate. (9 + 0.5 * 6) / 15 = 0.8.
    """
    assert concordance_index(RANKED, [1, 1, 1, 2, 2, 2]) == pytest.approx(0.8)
    assert _old_c_index(RANKED, [1, 1, 1, 2, 2, 2])[0] == 1.0


# ── valid input must score exactly as before ──────────────────────────

def test_a_perfect_ranking_still_scores_one():
    assert concordance_index(RANKED, RANKED) == 1.0
    assert _old_c_index(RANKED, RANKED)[0] == 1.0


def test_a_reversed_ranking_still_scores_zero():
    reversed_pred = list(reversed(RANKED))

    assert concordance_index(RANKED, reversed_pred) == 0.0
    assert _old_c_index(RANKED, reversed_pred)[0] == 0.0


def test_one_swapped_pair_scores_exactly_as_before():
    """14 of 15 pairs right. The fix must not move a genuine result."""
    swapped = [2.0, 1.0, 3.0, 4.0, 5.0, 6.0]

    assert concordance_index(RANKED, swapped) == pytest.approx(14 / 15)
    assert concordance_index(RANKED, swapped) == _old_c_index(RANKED, swapped)[0]


def test_the_score_is_a_plain_float():
    assert type(concordance_index(RANKED, RANKED)) is float


# ── nothing comparable is unknown, not chance ─────────────────────────

def test_fewer_than_two_samples_is_unknown_rather_than_chance():
    assert concordance_index([1.0], [7.0]) is None
    assert concordance_index([], []) is None


def test_an_entirely_tied_truth_is_unknown_rather_than_chance():
    """No pair carries an ordering to get right, so nothing was ranked."""
    assert concordance_index([5.0] * 6, RANKED) is None


def test_the_old_rule_reported_both_of_those_as_chance():
    assert _old_c_index([1.0], [7.0])[0] == 0.5
    assert _old_c_index([5.0] * 6, RANKED)[0] == 0.5


def test_the_docstring_argues_the_choice_between_half_and_none():
    """0.5 for no information, None for no data -- and it says why."""
    doc = concordance_index.__doc__ or ""

    assert "coin flip" in doc
    assert "None is reserved" in doc
    assert "0.5 = random, 1.0 = perfect concordance" not in doc


# ═══ ndcg_score: a negative ideal gain cannot invert the ratio ════════

def test_a_negative_relevance_is_refused_and_says_what_it_received():
    with pytest.raises(ValueError) as excinfo:
        ndcg_score([-10.0, -100.0, -1000.0, -10000.0], [4.0, 3.0, 2.0, 1.0])

    message = str(excinfo.value)
    assert "non-negative relevance" in message
    assert "-10000" in message, "the message names the value it got"
    assert "pIC50" in message, "and names the encoding to use instead"


def test_the_old_rule_scored_the_worst_ranking_above_perfect():
    """The caller's own expression, with the arithmetic it used to get.

    Four drugs at 10/100/1000/10000 uM; relevance = -actual_ic50.
    """
    relevance = -np.array([10.0, 100.0, 1000.0, 10000.0])
    perfect = -np.array([10.0, 100.0, 1000.0, 10000.0])
    worst = np.array([10.0, 100.0, 1000.0, 10000.0])

    assert _old_ndcg(relevance, perfect) == pytest.approx(1.0)
    assert _old_ndcg(relevance, worst) == pytest.approx(2.189661113397395)
    assert _old_ndcg(relevance, worst) > _old_ndcg(relevance, perfect), (
        "the normalisation inverted: worse ranking, higher score")


def test_an_ideal_gain_of_nothing_is_unknown_rather_than_the_worst_score():
    """Every relevance zero: nothing relevant to rank."""
    assert ndcg_score([0.0, 0.0, 0.0], [3.0, 2.0, 1.0]) is None
    assert _old_ndcg([0.0, 0.0, 0.0], [3.0, 2.0, 1.0]) == 0.0


def test_an_empty_ranking_is_unknown():
    assert ndcg_score([], []) is None


# ── valid input must score exactly as before ──────────────────────────

def test_a_valid_perfect_ranking_still_scores_one():
    assert ndcg_score([3, 2, 1, 0, 0], [1.0, 0.8, 0.6, 0.4, 0.2], k=5) == 1.0


def test_a_valid_bad_ranking_scores_the_same_number_as_before():
    """Pinned beside the claim: 0.5296 is what a reversed ranking of
    relevance [3, 2, 1, 0, 0] earns, unchanged by this fix."""
    got = ndcg_score([3, 2, 1, 0, 0], [0.2, 0.4, 0.6, 0.8, 1.0], k=5)

    assert got == pytest.approx(0.5296064560635351)
    assert got == pytest.approx(
        _old_ndcg([3, 2, 1, 0, 0], [0.2, 0.4, 0.6, 0.8, 1.0], k=5))


def test_a_non_negative_gain_expresses_lower_is_better_correctly():
    """What the caller needs to pass instead of a negated IC50.

    pIC50 = -log10(IC50 in M) is a non-negative gain for the same four
    drugs: [5, 4, 3, 2]. Perfect 1.000, reversed 0.814 -- ordered the
    right way round and inside the documented range, where the negated
    form gave 1.000 and 2.190.
    """
    actual_uM = np.array([10.0, 100.0, 1000.0, 10000.0])
    relevance = -np.log10(actual_uM * 1e-6)

    assert relevance.min() >= 0.0
    perfect = ndcg_score(relevance, -actual_uM)
    reversed_ = ndcg_score(relevance, actual_uM)

    assert perfect == pytest.approx(1.0)
    assert reversed_ == pytest.approx(0.8139720120311555)
    assert reversed_ < perfect


# ═══ the construct, not the characters ═══════════════════════════════

def _concordance_index_body_source() -> str:
    """Unparse the function from the AST.

    Deliberately NOT a substring search over the file: the fix carries a
    comment quoting the expression it replaced, so a plain `not in`
    search fires on its own explanation. ast drops comments entirely, so
    this matches the code shape and nothing else.
    """
    path = pathlib.Path(inspect.getsourcefile(concordance_index))
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "concordance_index":
            return "\n".join(ast.unparse(stmt) for stmt in node.body)
    raise AssertionError("concordance_index not found in the module AST")


def test_the_tie_in_the_prediction_is_tested_explicitly():
    body = _concordance_index_body_source()

    assert "y_pred[i] == y_pred[j]" in body, (
        "a tie in the prediction must get its own branch; without one it "
        "falls through to a concordant increment")


def test_no_branch_still_equates_two_less_than_comparisons():
    """The exact shape that scored a tie as a correct call."""
    body = _concordance_index_body_source()

    assert "(y_pred[i] < y_pred[j]) == (y_true[i] < y_true[j])" not in body


def test_no_counter_in_the_loop_is_write_only():
    """`tied` was incremented and read by nothing. Every name the loop
    increments must appear somewhere else in the function body."""
    body = _concordance_index_body_source()
    tree = ast.parse(body)

    incremented = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
    }
    assert incremented, "expected the pair loop to increment counters"

    for name in incremented:
        reads = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
        ]
        # An AugAssign target is Store-only, so every Load is a genuine
        # read somewhere other than its own increment.
        assert reads, f"{name!r} is incremented but never read"


# ═══ the caller boundary ═════════════════════════════════════════════

def test_the_drug_response_evaluator_can_no_longer_report_an_ndcg_above_one():
    """cognisom/eval/drug_response_eval.py is not fixed here -- it is not
    this change's file -- so this test is written to survive its fix:
    either the metric refuses the negated relevance it is handed now, or
    the caller has been changed to pass a gain and the number is in
    range. The one thing it forbids is the measured 2.190.
    """
    from cognisom.eval.drug_response_eval import DrugResponseEvaluator

    evaluator = DrugResponseEvaluator.__new__(DrugResponseEvaluator)
    actual = np.array([10.0, 100.0, 1000.0, 10000.0])
    worst_possible = np.array([10000.0, 1000.0, 100.0, 10.0])

    try:
        got = evaluator._evaluate_ranking(worst_possible, actual)
    except ValueError as exc:
        assert "non-negative relevance" in str(exc)
        return

    for key in ("ndcg_10", "ndcg_all"):
        assert got[key] is None or 0.0 <= got[key] <= 1.0, (
            f"{key} = {got[key]} for the worst possible ranking")
