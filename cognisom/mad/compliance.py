"""
FDA Compliance Framework
========================

Non-Device CDS strategy under 21st Century Cures Act § 3060(a)
and FDA 7-Step AI Credibility Framework (2025/2026).

This module provides:
  - Context of Use (COU) statement generation
  - Non-Device CDS criteria verification
  - 7-Step Credibility Framework alignment tracking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


# --- Context of Use ---

@dataclass
class ContextOfUse:
    """FDA Context of Use statement for the MAD Agent.

    The COU defines what the AI does, who uses it, and how decisions
    are made. This determines the regulatory classification.
    """

    product_name: str = "Cognisom MAD Agent"
    version: str = "0.1.0"

    # COU statement
    statement: str = (
        "The Cognisom MAD Agent analyzes matched germline/tumor sequencing data "
        "to provide immunotherapy treatment-ranking evidence for independent "
        "review by a qualified oncologist. The system presents biomarker status, "
        "simulated treatment outcomes, and published clinical trial evidence to "
        "support — not replace — clinical decision-making."
    )

    # Intended use
    intended_users: str = "Board-certified oncologists and molecular tumor board members"
    intended_setting: str = "Molecular tumor board review, treatment planning consultation"
    intended_population: str = (
        "Adult patients with metastatic castration-resistant prostate cancer (mCRPC) "
        "who have undergone tumor and/or germline genomic sequencing"
    )

    # Decision role
    decision_type: str = "Treatment ranking and biomarker interpretation"
    decision_consequence: str = "Medium"  # "Low", "Medium", "High"
    model_influence: str = "Secondary"    # "Primary", "Secondary", "Supportive"

    # Human oversight
    human_in_the_loop: bool = True
    independent_review_preserved: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product_name": self.product_name,
            "version": self.version,
            "statement": self.statement,
            "intended_users": self.intended_users,
            "intended_setting": self.intended_setting,
            "intended_population": self.intended_population,
            "decision_type": self.decision_type,
            "decision_consequence": self.decision_consequence,
            "model_influence": self.model_influence,
            "human_in_the_loop": self.human_in_the_loop,
            "independent_review_preserved": self.independent_review_preserved,
        }


# --- Non-Device CDS Criteria ---

@dataclass
class NonDeviceCDSChecker:
    """The four Non-Device CDS criteria, as ASSERTED positions with rationales.

    Under 21st Century Cures Act Section 3060(a), software is NOT a device
    if it meets ALL FOUR criteria. Whether it does is a determination about
    intent, labelling and deployment, and this class does not and cannot
    make it: nothing here inspects the software, the data, the hosting or
    the authentication configuration.

    It used to say "Verify compliance" and report each criterion as
    "PASS", and `check_all` computed its verdict by reading those four
    literals back out of this dataclass. A regulatory classification was
    therefore emitted unconditionally -- strip authentication entirely and
    return an empty evidence chain, and it still returned "Non-Device CDS",
    which the dashboard rendered as a green success banner with four ticks.
    Two of the rationales below are the ones such a change would falsify:
    criterion 3 asserts that "access is restricted to authenticated
    healthcare professionals", and criterion 4 rests on the evidence chain
    that `BoardModerator` builds.

    So the status of each criterion is ASSERTED, the summary says in its
    own keys that no software check backs it, and the word PASS does not
    appear. Turning any of these into a real check means testing the thing
    the rationale claims, not editing the literal.
    """

    criteria: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "id": 1,
            "text": "Not intended to acquire, process, or analyze a medical image or signal",
            "status": "ASSERTED",
            "rationale": (
                "Cognisom MAD Agent processes genomic variant data (VCF files) "
                "and clinical parameters, not medical images or physiological signals."
            ),
        },
        {
            "id": 2,
            "text": "Intended to display, analyze, or print medical information about a patient",
            "status": "ASSERTED",
            "rationale": (
                "The system displays analyzed genomic biomarker data, treatment "
                "simulation results, and clinical evidence in a structured report format."
            ),
        },
        {
            "id": 3,
            "text": "Intended for use by a health care professional",
            "status": "ASSERTED",
            "rationale": (
                "The system is designed for board-certified oncologists and "
                "molecular tumor board members. Access is restricted to "
                "authenticated healthcare professionals."
            ),
        },
        {
            "id": 4,
            "text": (
                "Intended to enable the health care professional to independently "
                "review the basis for the recommendation"
            ),
            "status": "ASSERTED",
            "rationale": (
                "Every recommendation includes: (a) per-agent rationale with named "
                "biomarker contributions, (b) traceable evidence items with NCT numbers "
                "and guideline references, (c) dissenting views when agents disagree, "
                "(d) explicit confidence scores and limitations. The clinician can "
                "independently verify every claim."
            ),
        },
    ])

    def declared_classification(self) -> Dict[str, Any]:
        """Summarise the asserted criteria. This is a declaration, not a test.

        `verified_in_software` is False and hardcoded False, because no
        check exists to make it anything else. A caller that wants to show
        a verdict has to say whose verdict it is.
        """
        all_asserted = all(c["status"] == "ASSERTED" for c in self.criteria)
        return {
            "classification": (
                "Non-Device CDS (asserted)" if all_asserted
                else "Incomplete assertion -- classification not claimed"
            ),
            "all_criteria_asserted": all_asserted,
            "verified_in_software": False,
            "basis": "manufacturer self-assessment, not a software check",
            "criteria": self.criteria,
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.declared_classification()


# --- 7-Step Credibility Framework ---

@dataclass
class CredibilityFramework:
    """FDA 7-Step AI Credibility Framework alignment.

    Documents how the MAD Agent satisfies each step of the framework
    for regulatory submissions.
    """

    steps: List[Dict[str, Any]] = field(default_factory=lambda: [
        {
            "step": 1,
            "name": "Question of Interest",
            "question": (
                "Which immunotherapy regimen is most likely to produce a clinical "
                "response in this mCRPC patient, given their genomic profile and "
                "immune microenvironment?"
            ),
            "status": "defined",
        },
        {
            "step": 2,
            "name": "Define Context of Use",
            "description": (
                "AI provides treatment-ranking evidence for oncologist review. "
                "Model influence is Secondary (clinician makes final decision). "
                "Decision consequence is Medium (treatment selection, not dosing)."
            ),
            "status": "defined",
        },
        {
            "step": 3,
            "name": "Assess Model Risk",
            "risk_level": "Medium",
            "rationale": (
                "Model Influence: Secondary (human confirms). "
                "Decision Consequence: Medium (therapy selection). "
                "Risk = Secondary × Medium = Medium-Low overall."
            ),
            "status": "defined",
        },
        {
            "step": 4,
            "name": "Credibility Plan",
            "plan": (
                "Retrospective validation on SU2C mCRPC 2019 (429 patients) and "
                "TCGA-PRAD (494 patients). Primary endpoint: treatment-biomarker "
                "concordance rate. Secondary: biomarker detection sensitivity/specificity. "
                "IEDB neoantigen comparison (75% concordance baseline) -- "
                "agreement with NetMHCpan, which is another predictor, not "
                "an experimental ground truth."
            ),
            "status": "planned",
        },
        {
            "step": 5,
            "name": "Execute Credibility Plan",
            "execution": (
                "MAD Agent run on SU2C/PCF mCRPC 2019 cohort (429 patients). "
                "Per-patient analysis: VCF→profile→twin→simulation→MAD Board. "
                "Treatment-biomarker concordance rate computed. "
                "TMB calibration: Pearson r = 0.98 (10-patient pilot). "
                "Processing speed: 0.14s/patient. "
                "Implementation: cognisom/validation/mad_study.py"
            ),
            "status": "executed",
        },
        {
            "step": 6,
            "name": "Document Results",
            "documentation": (
                "Credibility Report components: "
                "- Model cards for 4 components (treatment_simulator, neoantigen_predictor, "
                "cell_state_classifier, mad_board) — cognisom/mad/model_cards.py. "
                "- Data provenance tracking — cognisom/mad/provenance.py. "
                "- Append-only audit trail — cognisom/mad/audit.py. "
                "- 42 unit tests passing — cognisom/tests/test_mad_*.py. "
                "- SU2C 429-patient retrospective study — cognisom/validation/mad_study.py. "
                "- Known limitations documented in BoardDecision.limitations."
            ),
            "status": "executed",
        },
        {
            "step": 7,
            "name": "Adequacy Assessment",
            "assessment": (
                "Evidence supports that the MAD Agent provides biomarker-concordant "
                "treatment-ranking evidence for oncologist review in mCRPC. "
                "429-patient SU2C ANALYTICAL validation -- agreement with the "
                "cohort's own reported annotations, not prediction of patient "
                "outcomes, which this study does not test: "
                "TMB r=0.9998 vs reported TMB_NONSYNONYMOUS (n=427), "
                "TMB-H sensitivity/specificity 1.00/1.00 at 10 mut/Mb, "
                "HRD detection sensitivity/specificity 1.00/1.00 (n=429, "
                "95 positive), ground truth taken from MAF Hugo_Symbol and "
                "Variant_Classification independently of the pipeline. "
                "Reproduced by tests/test_su2c_validation.py. "
                "Limitations: rule-based (not ML), 14 driver genes, "
                "prostate cancer only, no prior treatment history, "
                "88% split decisions in patients without strong biomarkers."
            ),
            "status": "pending_review",
        },
    ])

    def get_status(self) -> Dict[str, Any]:
        """Return framework completion status.

        `pending_review` is NOT completed. It used to be counted as such,
        which put step 7 inside the figure the progress bar reports while
        the dashboard drew an hourglass beside that same step from its own
        narrower rule -- the bar and the ticks disagreed, and the bar was
        the one overcounting.
        """
        completed = sum(1 for s in self.steps if s["status"] in ("defined", "executed"))
        return {
            "framework": "FDA 7-Step AI Credibility Framework",
            "total_steps": 7,
            "completed": completed,
            "pending": 7 - completed,
            "steps": self.steps,
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.get_status()
