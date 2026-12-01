"""The SU2C study's metrics must be capable of being wrong.

Three numbers in `mad_study.py` could not be. The first two were
identities dressed as measurements; the third has a floor. All three are
reported on the MAD Agent page and in the exported
`mad_study_results.json`.

The HRD score is the long story below. The other two, in brief:

PARP CONCORDANCE counted `predicted_parp_candidate`, which is
`profile.has_dna_repair_defect` -- membership of a gene set containing
BRCA1 and BRCA2 -- against a denominator of `has_brca`. The numerator was
entailed by the denominator, so the metric was 1.0 for any cohort holding
one BRCA patient and 0.0 otherwise, with no third value reachable, while
its own docstring said it counted PARP *recommendations*. Its two siblings,
checkpoint and AR concordance, always read `mad_recommended`. It now does
too.

BIOMARKER CONCORDANCE, the study's primary endpoint, scores every patient
with neither a DNA-repair defect nor a high TMB as concordant, on the
reasoning that there is no biomarker to contradict. That is a fair
definition, but as a headline percentage it cannot fall below the
biomarker-negative share of the cohort, about three quarters of SU2C. The
definition is unchanged; what is added is the rate over the patients it
can actually discriminate, so the floored figure is no longer the only one
shown.

---

The HRD sensitivity/specificity must be capable of being wrong.

`MADStudy.compute_biomarker_accuracy` reported HRD detection at
sensitivity 1.00 and specificity 1.00. That figure agrees with the real,
independently measured one in `test_su2c_validation.py`, which is exactly
why it survived: a broken metric that happens to match the truth looks
validated. It was not a measurement. Two separate defects produced it.

1. SPECIFICITY WAS 1.00 BY CONSTRUCTION, FOR ANY INPUT. The only branch
   that would have counted a false positive -- a patient predicted HRD
   through ATM, CDK12, PALB2 or CHEK2 rather than BRCA -- was `pass`, with
   the comment "could be ATM/CDK12 -- not false positive, skip". Nothing
   anywhere incremented `false_positives` for HRD, so specificity was
   TN/(TN+0) = 1.00 whatever the pipeline did. This is a property of the
   scoring code and needs no cohort to demonstrate.

2. SENSITIVITY WAS 1.00 BECAUSE THE LABEL IMPLIED THE PREDICTION. Ground
   truth was `has_brca` and the prediction was `has_hrd`; both are read off
   the same parsed profile, and `has_dna_repair_defect` tests membership of
   a set that contains BRCA1 and BRCA2. So a BRCA-positive patient always
   satisfied the prediction and a false negative was unreachable.

Together they meant the metric could not fail, and the patients who would
have discriminated -- HRD-positive through a non-BRCA gene -- were the ones
dropped on the way.

The fix scores HRD against `maf_hrd_truth`, taken from Hugo_Symbol and
Variant_Classification in the raw MAF and so independent of every stage
being measured, counts all four cells, and omits the row entirely rather
than reporting a perfect score when no ground truth is available.

These are unit tests over hand-built results: they need no cohort, and the
real-cohort measurement they protect stays in
`test_su2c_validation.py::test_hrd_detection_recovers_every_patient_in_the_maf`.
"""
from cognisom.genomics.patient_profile import PatientProfile
from cognisom.validation.mad_study import (
    BiomarkerAccuracy,
    MADStudy,
    PatientStudyResult,
)


def _concordance(results):
    return MADStudy().compute_concordance(results)


def _result(maf_truth, predicted, *, brca=False, patient_id="p"):
    """One study row, with no TMB ground truth so only HRD is scored."""
    return PatientStudyResult(
        patient_id=patient_id,
        actual_tmb=0.0,  # excluded from the TMB metric
        maf_hrd_truth=maf_truth,
        has_hrd=predicted,
        has_brca=brca,
    )


def _hrd(results):
    rows = {r.biomarker: r for r in MADStudy().compute_biomarker_accuracy(results)}
    return rows.get("HRD")


def _old_rule(results):
    """The scoring this file replaced, kept so its blind spot stays visible."""
    acc = BiomarkerAccuracy(biomarker="HRD")
    for r in results:
        if r.has_brca and r.has_hrd:
            acc.true_positives += 1
        elif r.has_brca and not r.has_hrd:
            acc.false_negatives += 1
        elif not r.has_brca and r.has_hrd:
            pass  # "could be ATM/CDK12 -- not false positive, skip"
        else:
            acc.true_negatives += 1
    return acc


# ── The old metric could not be wrong ───────────────────────────────

def test_the_old_rule_scored_twenty_wrongly_flagged_patients_as_perfect():
    """Same cohort, two answers: 1.00 under the old rule, 0.33 under the new.

    Twenty patients are called HRD and none of them are; ten more are
    correctly called negative, so a true negative exists and specificity
    is a real number rather than a zero-denominator guard. The old rule
    discards the twenty and reports a perfect score off the ten.
    """
    wrongly_flagged = [_result(False, True, patient_id=f"fp{i}") for i in range(20)]
    true_negatives = [_result(False, False, patient_id=f"tn{i}") for i in range(10)]
    results = wrongly_flagged + true_negatives

    old = _old_rule(results)

    assert old.false_positives == 0
    assert old.specificity == 1.0
    assert old.to_dict()["total"] == 10, "the twenty were dropped, not scored"

    # The same input, scored against the MAF.
    new = _hrd(results)

    assert new.false_positives == 20
    assert round(new.specificity, 3) == 0.333
    assert new.to_dict()["total"] == 30


def test_the_old_rule_could_not_count_a_false_positive_for_any_input():
    """A property of the code, so it holds across every combination."""
    for truth in (False, True):
        for predicted in (False, True):
            for brca in (False, True):
                old = _old_rule([_result(truth, predicted, brca=brca)])
                assert old.false_positives == 0


def test_the_old_ground_truth_label_implied_its_own_prediction():
    """BRCA1/BRCA2 are inside the repair-gene set, so sensitivity was 1.00.

    This is why the second half of the figure could not fail either: the
    label `has_brca` entails the prediction `has_dna_repair_defect`.
    """
    profile = PatientProfile(patient_id="brca-only")
    profile.affected_genes = ["BRCA2"]

    assert profile.has_dna_repair_defect is True

    # So the combination that would have been a false negative -- BRCA
    # positive, HRD not predicted -- is unreachable from the pipeline.
    old = _old_rule([_result(True, True, brca=True)])
    assert old.false_negatives == 0
    assert old.sensitivity == 1.0


# ── The new metric can be wrong ─────────────────────────────────────

def test_a_predictor_that_flags_everyone_now_loses_specificity():
    results = [_result(False, True, patient_id=f"p{i}") for i in range(20)]

    hrd = _hrd(results)

    assert hrd.false_positives == 20
    assert hrd.specificity == 0.0
    assert hrd.to_dict()["total"] == 20, "no patient is dropped"


def test_a_predictor_that_misses_hrd_patients_now_loses_sensitivity():
    results = [_result(True, False, patient_id=f"p{i}") for i in range(10)]

    hrd = _hrd(results)

    assert hrd.false_negatives == 10
    assert hrd.sensitivity == 0.0


def test_an_hrd_patient_found_through_a_non_brca_gene_is_scored_not_skipped():
    """The ATM/CDK12/PALB2/CHEK2 patients the old rule discarded.

    These are the only patients whose truth and prediction can disagree
    under the old labelling, so dropping them is what made the metric
    vacuous.
    """
    atm_positive = _result(True, True, brca=False)

    assert _old_rule([atm_positive]).to_dict()["total"] == 0
    assert _hrd([atm_positive]).true_positives == 1


def test_a_correct_predictor_still_scores_perfectly():
    """The fix must not manufacture failure where there is none."""
    results = (
        [_result(True, True, patient_id=f"pos{i}") for i in range(5)]
        + [_result(False, False, patient_id=f"neg{i}") for i in range(15)]
    )

    hrd = _hrd(results)

    assert (hrd.sensitivity, hrd.specificity) == (1.0, 1.0)
    assert (hrd.true_positives, hrd.true_negatives) == (5, 15)
    assert (hrd.false_positives, hrd.false_negatives) == (0, 0)


# ── Absent ground truth is reported as absent ───────────────────────

def test_hrd_is_omitted_rather_than_reported_perfect_without_ground_truth():
    """A score of 1.00/1.00 over nothing is the failure mode being removed."""
    results = [_result(None, True, patient_id=f"p{i}") for i in range(10)]

    rows = {r.biomarker for r in MADStudy().compute_biomarker_accuracy(results)}

    assert "HRD" not in rows


def test_patients_without_maf_truth_are_excluded_not_counted_as_negative():
    scored = _result(True, True, patient_id="known")
    unknown = _result(None, True, patient_id="unknown")

    hrd = _hrd([scored, unknown])

    assert hrd.to_dict()["total"] == 1
    assert hrd.true_positives == 1


def test_a_patient_whose_analysis_failed_is_not_counted_as_a_true_negative():
    """`run_full_study` appends a bare row when a patient raises.

    Under the old rule that row read as has_brca False and has_hrd False
    and fell through to the true-negative branch, so every crashed
    analysis quietly padded the specificity denominator with a patient
    nobody had looked at. A row with no ground truth must not be
    evidence of a correct negative call.
    """
    crashed = PatientStudyResult(patient_id="boom", actual_treatment="docetaxel")

    assert crashed.maf_hrd_truth is None, "the bare row carries no truth"
    assert _old_rule([crashed]).true_negatives == 1, "this is what it used to do"
    assert _hrd([crashed]) is None, "no scorable patient, so no HRD row"


# ── The TMB row is independent and must be unaffected ───────────────

def test_tmb_accuracy_is_still_scored_against_the_cohorts_own_value():
    """TMB truth comes from the cohort, not the profile, so it was sound."""
    results = [
        PatientStudyResult(
            patient_id="tmb-h",
            actual_tmb=20.0,
            actual_tmb_high=True,
            predicted_tmb_high=False,  # a miss, and it must register
            maf_hrd_truth=False,
        )
    ]

    tmb = {r.biomarker: r for r in MADStudy().compute_biomarker_accuracy(results)}["TMB_high"]

    assert tmb.false_negatives == 1
    assert tmb.sensitivity == 0.0


# ── PARP concordance reads the recommendation ───────────────────────

def _brca(recommended, patient_id="p"):
    """A BRCA-positive patient. `predicted_parp_candidate` is True because
    BRCA implies a DNA-repair defect, which is the entailment that made the
    old metric vacuous."""
    return PatientStudyResult(
        patient_id=patient_id,
        has_brca=True,
        has_hrd=True,
        predicted_parp_candidate=True,
        mad_recommended=recommended,
    )


def test_parp_concordance_is_zero_when_no_parp_is_recommended():
    """The old metric returned 1.0 here: a board recommending nothing."""
    results = [_brca("", patient_id="a"), _brca("", patient_id="b")]

    assert _concordance(results).parp_concordance == 0.0


def test_parp_concordance_is_one_when_parp_is_recommended():
    results = [_brca("olaparib", patient_id="a"),
               _brca("olaparib_pembro_combo", patient_id="b")]

    assert _concordance(results).parp_concordance == 1.0


def test_parp_concordance_has_a_third_value():
    """It used to be 1.0 or 0.0 and nothing between, because the numerator
    was a restatement of the denominator."""
    results = [_brca("olaparib", patient_id="a"), _brca("docetaxel", patient_id="b")]

    assert _concordance(results).parp_concordance == 0.5


def test_a_wrong_drug_for_a_brca_patient_lowers_parp_concordance():
    results = [_brca("docetaxel", patient_id="a")]

    assert _concordance(results).parp_concordance == 0.0


# ── The primary endpoint's floor is visible ─────────────────────────

def test_the_all_patient_rate_is_floored_by_the_biomarker_negative_share():
    """Six of eight patients carry no biomarker, so they are concordant
    whatever was recommended, and the headline cannot read below 75%."""
    results = (
        [PatientStudyResult(patient_id=f"pos{i}", has_hrd=True,
                            biomarker_concordant=False, mad_recommended="")
         for i in range(2)]
        + [PatientStudyResult(patient_id=f"neg{i}", biomarker_concordant=True,
                              mad_recommended="")
           for i in range(6)]
    )

    conc = _concordance(results)

    assert conc.biomarker_concordance_rate == 0.75, "the floor"
    assert conc.biomarker_evaluable == 2
    assert conc.biomarker_concordance_rate_evaluable == 0.0, (
        "every patient with a biomarker got the wrong recommendation, and "
        "this is the figure that says so")


def test_the_evaluable_rate_counts_only_biomarker_carriers():
    results = [
        PatientStudyResult(patient_id="hrd", has_hrd=True, biomarker_concordant=True),
        PatientStudyResult(patient_id="tmb", predicted_tmb_high=True,
                           biomarker_concordant=False),
        PatientStudyResult(patient_id="none", biomarker_concordant=True),
    ]

    conc = _concordance(results)

    assert conc.biomarker_evaluable == 2, "the HRD and the TMB-high patient"
    assert conc.biomarker_concordance_rate_evaluable == 0.5


def test_both_rates_are_exported():
    """The floored one stays, so nothing silently changes meaning; the
    evaluable one is published beside it."""
    exported = _concordance(
        [PatientStudyResult(patient_id="p", has_hrd=True,
                            biomarker_concordant=True)]).to_dict()

    assert "biomarker_concordance_rate" in exported
    assert "biomarker_concordance_rate_evaluable" in exported
    assert "biomarker_evaluable" in exported
