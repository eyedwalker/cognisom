"""
IEDB Epitope Validation
=========================

Validates Cognisom's neoantigen binding predictor against the Immune
Epitope Database (IEDB) gold-standard predictions (NetMHCpan 4.1).

Tests a panel of known epitope-MHC binding pairs to measure:
1. Correlation between Cognisom and IEDB predicted IC50 values
2. Binder/non-binder classification concordance
3. Sensitivity and specificity against the panel's EXPERIMENTAL labels

Items 1 and 2 compare this predictor with another predictor, so they
measure agreement, not correctness: NetMHCpan is itself a model. Item 3
is the one scored against experiment, using the `expected` label each
entry in VALIDATION_EPITOPES carries.

AN UNREACHABLE IEDB IS NOT A RESULT. `query_iedb` used to swallow every
exception, every non-200 and every change to the response format and
return `50000.0, 50.0` with the comment "Default: non-binder". Downstream
that was indistinguishable from a measurement, so with IEDB unreachable
every peptide became an "actual non-binder": the truth side of the
comparison collapsed to a constant, and the page reported concordance
100% and specificity 100% for a predictor that had called all fifteen
experimentally validated binders in the panel non-binders, with no
network contact at all. A failed query is now recorded as unavailable and excluded, and the
IEDB-derived figures are None rather than perfect when nothing answered.

IEDB API: http://tools-cluster-interface.iedb.org/tools_api/mhci/

Citation:
    Vita et al. The Immune Epitope Database (IEDB): 2018 update.
    Nucleic Acids Res. 2019; 47:D339-D343. PMID: 30357391
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests
import numpy as np

logger = logging.getLogger(__name__)

IEDB_API = "http://tools-cluster-interface.iedb.org/tools_api/mhci/"

# Known epitopes for validation (experimentally validated binders)
VALIDATION_EPITOPES = [
    # (peptide, allele, expected_binding: "strong"/"weak"/"non", source)
    # HIV epitopes (gold standard)
    ("SLYNTVATL", "HLA-A*02:01", "strong", "HIV Gag p17"),
    ("ILKEPVHGV", "HLA-A*02:01", "strong", "HIV Pol RT"),
    ("FLGKIWPSY", "HLA-A*24:02", "strong", "HIV Nef"),
    # Cancer neoantigens (published)
    ("KQSSKALQR", "HLA-A*03:01", "strong", "KRAS G12D neoantigen"),
    ("VVGAVGVGK", "HLA-A*03:01", "strong", "KRAS G12V neoantigen"),
    ("KLVVVGADGV", "HLA-A*02:01", "strong", "KRAS G12D 10mer"),
    # Prostate cancer related
    ("FLTPKKLQCV", "HLA-A*02:01", "strong", "PSA peptide"),
    ("VISNDVCAQV", "HLA-A*02:01", "weak", "PSMA peptide"),
    # Known non-binders (negative controls)
    ("AAAAAAAAAA", "HLA-A*02:01", "non", "Poly-A negative control"),
    ("GGGGGGGGGG", "HLA-A*02:01", "non", "Poly-G negative control"),
    ("DDDDDDDDDD", "HLA-A*02:01", "non", "Poly-D negative control (charged)"),
    # Additional validated peptides
    ("GILGFVFTL", "HLA-A*02:01", "strong", "Influenza M1"),
    ("NLVPMVATV", "HLA-A*02:01", "strong", "CMV pp65"),
    ("GLCTLVAML", "HLA-A*02:01", "strong", "EBV BMLF1"),
    ("TPRVTGGGAM", "HLA-B*07:02", "strong", "CMV pp65 B7"),
    ("RPHERNGFTVL", "HLA-B*07:02", "strong", "CMV pp65 B7 11mer"),
    ("YVLDHLIVV", "HLA-A*02:01", "weak", "HCV NS3"),
    ("CINGVCWTV", "HLA-A*02:01", "weak", "HCV NS3-2"),
    # More non-binders
    ("EEEEEEEEE", "HLA-A*02:01", "non", "Poly-E negative"),
    ("KKKKKKKKKK", "HLA-A*02:01", "non", "Poly-K negative"),
]


@dataclass
class EpitopeResult:
    peptide: str
    allele: str
    expected: str  # "strong", "weak", "non"
    source: str
    # IEDB prediction
    iedb_ic50: float = 0.0
    iedb_percentile: float = 0.0
    iedb_class: str = ""
    iedb_available: bool = False
    """False when IEDB did not answer. Such a row is excluded from every
    IEDB-derived figure instead of counting as an observed non-binder."""
    # Cognisom prediction
    cognisom_ic50: float = 0.0
    cognisom_class: str = ""
    # Concordance
    concordant: bool = False


@dataclass
class IEDBValidationSummary:
    n_peptides: int = 0
    n_concordant: int = 0

    n_iedb_unavailable: int = 0
    """Peptides IEDB did not answer for. These are excluded, not counted."""

    @property
    def n_iedb_compared(self) -> int:
        return self.n_peptides - self.n_iedb_unavailable

    @property
    def iedb_comparison_possible(self) -> bool:
        return self.n_iedb_compared > 0

    # All of these are agreement with IEDB, over n_iedb_compared peptides,
    # and are None when IEDB answered for none of them.
    concordance_rate: Optional[float] = None
    true_positive: int = 0  # Cognisom says binder, IEDB says binder
    false_negative: int = 0  # Cognisom says non-binder, IEDB says binder
    true_negative: int = 0  # Both say non-binder
    false_positive: int = 0  # Cognisom says binder, IEDB says non-binder
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    # IC50 correlation
    correlation: Optional[float] = None

    # Against the panel's experimental labels, which need no network.
    exp_true_positive: int = 0
    exp_false_negative: int = 0
    exp_true_negative: int = 0
    exp_false_positive: int = 0
    sensitivity_vs_experiment: Optional[float] = None
    """Of the panel's experimentally validated binders, the share Cognisom
    calls binders. This is the only figure here scored against experiment
    rather than against another predictor, and it was advertised in the
    module docstring while no code computed it."""
    specificity_vs_experiment: Optional[float] = None
    results: List[EpitopeResult] = field(default_factory=list)
    total_time_seconds: float = 0.0

    def to_dict(self) -> Dict:
        def pct(value):
            return None if value is None else round(value * 100, 1)

        return {
            "n_peptides": self.n_peptides,
            # Against the panel's experimental labels.
            "sensitivity_vs_experiment": pct(self.sensitivity_vs_experiment),
            "specificity_vs_experiment": pct(self.specificity_vs_experiment),
            "exp_true_positive": self.exp_true_positive,
            "exp_false_negative": self.exp_false_negative,
            "exp_true_negative": self.exp_true_negative,
            "exp_false_positive": self.exp_false_positive,
            # Agreement with IEDB, None if IEDB answered for nothing.
            "n_iedb_compared": self.n_iedb_compared,
            "n_iedb_unavailable": self.n_iedb_unavailable,
            "iedb_comparison_possible": self.iedb_comparison_possible,
            "concordance_rate": pct(self.concordance_rate),
            "sensitivity": pct(self.sensitivity),
            "specificity": pct(self.specificity),
            "correlation": (None if self.correlation is None
                            else round(self.correlation, 3)),
            "true_positive": self.true_positive,
            "false_negative": self.false_negative,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "total_time_seconds": round(self.total_time_seconds, 1),
            "citation": "Vita et al. NAR 2019; PMID: 30357391",
        }


class IEDBValidator:
    """Validate Cognisom neoantigen predictions against IEDB."""

    def __init__(self):
        self.session = requests.Session()

    def query_iedb(self, peptide: str, allele: str) -> Optional[Tuple[float, float]]:
        """Query IEDB API for MHC binding prediction.

        Returns (ic50_nm, percentile_rank), or None if IEDB did not answer
        with a value this code could parse. None means "not measured" and
        must never be folded in as a non-binder -- see the module
        docstring for what that cost.
        """
        try:
            resp = self.session.post(IEDB_API, data={
                "method": "ann",  # NetMHCpan
                "sequence_text": peptide,
                "allele": allele,
                "length": str(len(peptide)),
            }, timeout=30)

            if resp.status_code == 200:
                lines = resp.text.strip().split("\n")
                if len(lines) >= 2:
                    parts = lines[1].split("\t")
                    if len(parts) >= 7:
                        ic50 = float(parts[6])
                        percentile = float(parts[7]) if len(parts) > 7 else 50.0
                        return ic50, percentile
        except Exception as e:
            logger.warning("IEDB query failed for %s / %s: %s", peptide, allele, e)
            return None

        logger.warning(
            "IEDB gave no parseable value for %s / %s (status %s)",
            peptide, allele, getattr(resp, "status_code", "?"),
        )
        return None

    def predict_cognisom(self, peptide: str, allele: str) -> float:
        """Get Cognisom's binding prediction for a peptide."""
        from cognisom.genomics.neoantigen_predictor import NeoantigenPredictor
        predictor = NeoantigenPredictor()
        ic50 = predictor._predict_binding(peptide, allele)
        return ic50

    def classify(self, ic50: float) -> str:
        """Classify IC50 into binding category."""
        if ic50 < 50:
            return "strong"
        elif ic50 < 500:
            return "weak"
        return "non"

    def run_validation(self, progress_callback=None) -> IEDBValidationSummary:
        """Run full IEDB validation panel."""
        summary = IEDBValidationSummary()
        t0 = time.time()

        total = len(VALIDATION_EPITOPES)
        summary.n_peptides = total

        iedb_ic50s = []
        cognisom_ic50s = []

        for i, (peptide, allele, expected, source) in enumerate(VALIDATION_EPITOPES):
            if progress_callback:
                progress_callback(i + 1, total, f"{peptide} / {allele}")

            result = EpitopeResult(
                peptide=peptide, allele=allele,
                expected=expected, source=source,
            )

            # Cognisom prediction. This needs no network, so it is always
            # available and always scored against the experimental label.
            cognisom_ic50 = self.predict_cognisom(peptide, allele)
            result.cognisom_ic50 = cognisom_ic50
            result.cognisom_class = self.classify(cognisom_ic50)
            cog_binder = result.cognisom_class in ("strong", "weak")

            # Against experiment: the panel's own `expected` label.
            if expected in ("strong", "weak"):
                if cog_binder:
                    summary.exp_true_positive += 1
                else:
                    summary.exp_false_negative += 1
            else:
                if cog_binder:
                    summary.exp_false_positive += 1
                else:
                    summary.exp_true_negative += 1

            # IEDB prediction, which may not arrive.
            answer = self.query_iedb(peptide, allele)
            if answer is None:
                result.iedb_available = False
                result.iedb_class = "unavailable"
                summary.n_iedb_unavailable += 1
            else:
                iedb_ic50, iedb_pct = answer
                result.iedb_available = True
                result.iedb_ic50 = iedb_ic50
                result.iedb_percentile = iedb_pct
                result.iedb_class = self.classify(iedb_ic50)

                # Concordance (both agree on binder vs non-binder)
                iedb_binder = result.iedb_class in ("strong", "weak")
                result.concordant = (iedb_binder == cog_binder)

                # Confusion matrix, IEDB as the reference
                if iedb_binder and cog_binder:
                    summary.true_positive += 1
                elif iedb_binder and not cog_binder:
                    summary.false_negative += 1
                elif not iedb_binder and not cog_binder:
                    summary.true_negative += 1
                else:
                    summary.false_positive += 1

                iedb_ic50s.append(iedb_ic50)
                cognisom_ic50s.append(cognisom_ic50)

            summary.results.append(result)

            time.sleep(0.5)  # Rate limit IEDB API

        # Against experiment. Needs no network, so it is always reported.
        exp_binders = summary.exp_true_positive + summary.exp_false_negative
        exp_nonbinders = summary.exp_true_negative + summary.exp_false_positive
        if exp_binders:
            summary.sensitivity_vs_experiment = (
                summary.exp_true_positive / exp_binders)
        if exp_nonbinders:
            summary.specificity_vs_experiment = (
                summary.exp_true_negative / exp_nonbinders)

        # Agreement with IEDB, over the peptides IEDB actually answered
        # for. A ratio with an empty denominator is left as None rather
        # than divided by max(1, 0), which printed 0.0 or 1.0 as a score.
        summary.n_concordant = sum(
            1 for r in summary.results if r.iedb_available and r.concordant)
        compared = summary.n_iedb_compared
        if compared:
            summary.concordance_rate = summary.n_concordant / compared

        tp_fn = summary.true_positive + summary.false_negative
        tn_fp = summary.true_negative + summary.false_positive
        if tp_fn:
            summary.sensitivity = summary.true_positive / tp_fn
        if tn_fp:
            summary.specificity = summary.true_negative / tn_fp

        # IC50 correlation (log scale)
        if len(iedb_ic50s) > 2:
            log_iedb = np.log10(np.clip(iedb_ic50s, 1, 50000))
            log_cog = np.log10(np.clip(cognisom_ic50s, 1, 50000))
            summary.correlation = float(np.corrcoef(log_iedb, log_cog)[0, 1])

        summary.total_time_seconds = time.time() - t0

        if summary.iedb_comparison_possible:
            logger.info(
                "IEDB validation: %d/%d concordant over the %d IEDB answered "
                "for (%d unavailable); vs experiment sensitivity=%s "
                "specificity=%s",
                summary.n_concordant, summary.n_iedb_compared,
                summary.n_iedb_compared, summary.n_iedb_unavailable,
                summary.sensitivity_vs_experiment,
                summary.specificity_vs_experiment,
            )
        else:
            logger.warning(
                "IEDB answered for none of %d peptides, so no agreement "
                "figure is reported. Against the panel's experimental "
                "labels: sensitivity=%s specificity=%s",
                total, summary.sensitivity_vs_experiment,
                summary.specificity_vs_experiment,
            )
        return summary
