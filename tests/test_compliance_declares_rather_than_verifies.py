"""A regulatory classification must not be presented as a software check.

`NonDeviceCDSChecker` held four criteria whose `status` was the literal
string "PASS", and `check_all` computed its verdict by reading those four
literals back out of the same dataclass. It took no arguments and
inspected nothing: not the software, not the data, not the hosting, not
the authentication configuration. It returned "Non-Device CDS"
unconditionally, and the MAD Agent page rendered that as a green success
banner with four ticks -- a 21st Century Cures Act classification shown as
something this code had verified.

Two of the rationales are the ones a regression would falsify. Criterion 3
asserts that "access is restricted to authenticated healthcare
professionals"; criterion 4 rests on the evidence chain `BoardModerator`
builds. Remove authentication and return an empty evidence chain and the
old code still reported all four criteria PASS.

The determination is a manufacturer self-assessment, which is legitimate.
Presenting it as a computed result is not. So the criteria are ASSERTED,
the summary carries `verified_in_software: False`, and the word PASS is
gone. These tests pin that, and pin that the structure still responds if
an assertion is withdrawn -- the point is honesty about provenance, not a
constant.
"""
from cognisom.mad.compliance import CredibilityFramework, NonDeviceCDSChecker


# ── it says what it is ──────────────────────────────────────────────

def test_the_classification_is_labelled_as_asserted():
    result = NonDeviceCDSChecker().declared_classification()

    assert result["classification"] == "Non-Device CDS (asserted)"
    assert "asserted" in result["classification"].lower()


def test_the_summary_states_that_no_software_check_backs_it():
    result = NonDeviceCDSChecker().declared_classification()

    assert result["verified_in_software"] is False
    assert "self-assessment" in result["basis"]


def test_no_criterion_claims_to_have_passed():
    """"PASS" reads as a test result. These are positions, not results."""
    checker = NonDeviceCDSChecker()

    statuses = {c["status"] for c in checker.criteria}

    assert statuses == {"ASSERTED"}
    assert "PASS" not in statuses


def test_every_criterion_still_carries_its_reasoning():
    """The rationales are the substance; an assertion without one is worse
    than a check that does nothing."""
    for criterion in NonDeviceCDSChecker().criteria:
        assert criterion["rationale"].strip(), criterion["id"]
        assert criterion["text"].strip(), criterion["id"]


def test_the_exported_dict_is_the_declaration():
    """`to_dict` feeds the MCP server, so it must carry the same framing."""
    exported = NonDeviceCDSChecker().to_dict()

    assert exported["verified_in_software"] is False
    assert exported["classification"] == "Non-Device CDS (asserted)"


# ── and it still responds ───────────────────────────────────────────

def test_withdrawing_an_assertion_withdraws_the_classification():
    """Honest framing, not a hardcoded string: if a criterion is no longer
    asserted, the summary stops claiming the classification."""
    checker = NonDeviceCDSChecker()
    checker.criteria[2]["status"] = "NOT_ASSERTED"

    result = checker.declared_classification()

    assert result["all_criteria_asserted"] is False
    assert result["classification"] != "Non-Device CDS (asserted)"
    assert "not claimed" in result["classification"]


# ── the framework progress bar ──────────────────────────────────────

def test_pending_review_is_not_counted_as_completed():
    """Step 7 is `pending_review`. It used to be inside the number the
    progress bar reported, while the dashboard drew an hourglass beside
    that same step from its own narrower rule."""
    framework = CredibilityFramework()
    status = framework.get_status()

    pending_review = [s for s in framework.steps
                      if s["status"] == "pending_review"]
    assert pending_review, "this test is about that state existing"

    completed_states = {s["status"] for s in framework.steps
                        if s["status"] in ("defined", "executed")}
    assert status["completed"] == len(
        [s for s in framework.steps if s["status"] in completed_states])
    assert status["completed"] + status["pending"] == status["total_steps"]

    # The bar and the dashboard's own icon rule now agree.
    icon_ticked = [s for s in framework.steps
                   if s["status"] in ("defined", "executed")]
    assert status["completed"] == len(icon_ticked)
