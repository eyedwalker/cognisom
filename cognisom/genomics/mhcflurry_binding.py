"""
MHCflurry Binding Prediction
==============================

Production-grade MHC-I peptide binding prediction using MHCflurry 2.0.
Replaces the simplified position-weight matrix (PWM) in neoantigen_predictor.py.

MHCflurry:
  - Trained on >400,000 experimental binding measurements
  - Supports 300+ HLA-I alleles
  - AUC >0.95 for most common alleles
  - Includes presentation score (binding + processing)
  - Open source: pip install mhcflurry

Falls back to the existing PWM if MHCflurry is not installed or fails.

References:
  O'Donnell et al., Cell Systems 2020
  https://github.com/openvax/mhcflurry
"""

from __future__ import annotations

import logging
import math as _math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class MHCflurryUnavailableError(RuntimeError):
    """
    Raised when MHCflurry cannot be loaded and the approximate PWM fallback
    has not been explicitly opted into via COGNISOM_ALLOW_PWM_FALLBACK.
    """

logger = logging.getLogger(__name__)

# Lazy-loaded predictor (MHCflurry models are ~500 MB)
_predictor = None
_available = None
# Why the load failed, kept so that the refusal below survives repeat calls.
_failure_message = None


def is_mhcflurry_available() -> bool:
    """Check if MHCflurry is installed and models are downloaded."""
    global _available, _predictor, _failure_message

    if _available is True:
        return True

    # A previous call already failed. Re-run the decision rather than
    # returning a cached False: _fail_or_warn raises unless the operator
    # has opted into the PWM scorer, and caching the False made the very
    # first call the only one that ever refused -- every later call in the
    # same process returned False silently, which is exactly the silent
    # downgrade this guard exists to prevent.
    if _failure_message is not None:
        _fail_or_warn(_failure_message)
        return False

    try:
        from mhcflurry import Class1PresentationPredictor
        _predictor = Class1PresentationPredictor.load()
        _available = True
        logger.info("MHCflurry loaded: %d supported alleles",
                     len(_predictor.supported_alleles))
    except ImportError as e:
        _failure_message = (
            f"MHCflurry is not importable ({e}). Note that mhcflurry 2.0.6 "
            f"requires Python <= 3.12; it imports the stdlib `pipes` module, "
            f"which was removed in 3.13."
        )
        _fail_or_warn(_failure_message)
        _available = False
    except Exception as e:
        _failure_message = f"MHCflurry failed to load: {e}"
        _fail_or_warn(_failure_message)
        _available = False

    return bool(_available)


def _fail_or_warn(message: str) -> None:
    """
    Refuse to silently downgrade to the PWM scorer.

    The fallback's scoring is quantised to a handful of IC50 values and its
    best achievable score (52.8 nM) is above the 50 nM strong-binder
    threshold, so strong_binder_count is structurally always zero. That is
    acceptable for a local demo and not acceptable for anything presented as
    a prediction, so enabling it has to be a deliberate act.
    """
    if os.environ.get("COGNISOM_ALLOW_PWM_FALLBACK", "").lower() in ("1", "true", "yes"):
        logger.warning(
            "%s -- falling back to the position-weight-matrix scorer because "
            "COGNISOM_ALLOW_PWM_FALLBACK is set. Affinities are approximate "
            "and no peptide will be reported as a strong binder.", message
        )
        return
    raise MHCflurryUnavailableError(
        f"{message}\n\n"
        f"Install it with `pip install mhcflurry==2.0.6` followed by "
        f"`mhcflurry-downloads fetch models_class1_presentation`.\n"
        f"To run anyway with the approximate PWM scorer, set "
        f"COGNISOM_ALLOW_PWM_FALLBACK=1 -- results are not publication grade."
    )


# Canonical scorer names. Reports, model cards and provenance records all
# describe the same run, so they must not each invent their own spelling.
MHCFLURRY_SCORER = "mhcflurry-2.0.6"
PWM_SCORER = "pwm-fallback"
NO_SCORER = "unavailable"


def active_scorer_name() -> str:
    """Which scorer will actually run, determined without raising.

    Provenance records, model cards and agent `model_versions` blocks used
    to hardcode "pwm-v1" regardless of what ran. That is wrong in both
    directions: it mislabels a real MHCflurry run in production, and an
    audit record that misstates the model is worse than one that omits it.
    Call this instead of naming a scorer inline.
    """
    try:
        if is_mhcflurry_available():
            return MHCFLURRY_SCORER
    except MHCflurryUnavailableError:
        # Not installed and the PWM fallback has not been opted into, so
        # no scorer is usable at all.
        return NO_SCORER
    return PWM_SCORER


def reset_availability():
    """Reset cached availability check (useful after installing models)."""
    global _available, _predictor, _failure_message
    _available = None
    _predictor = None
    _failure_message = None


def get_predictor():
    """Get the lazily-loaded MHCflurry predictor."""
    global _predictor
    if _predictor is None:
        from mhcflurry import Class1PresentationPredictor
        _predictor = Class1PresentationPredictor.load()
    return _predictor


@dataclass
class BindingResult:
    """Result of a peptide-MHC binding prediction."""

    peptide: str
    hla_allele: str
    affinity_nm: float
    """Predicted IC50 in nanomolar. Lower = stronger binding."""

    percentile_rank: Optional[float]
    """Percentile rank (0-100). Lower = stronger binding.

    ``None`` on the approximate path. A percentile is a position in the
    distribution of this allele's affinities for random peptides, and the
    motif scorer has no such distribution -- the fallback used to compute
    ``min(100, ic50 / 500 * 50)``, which is a rescaled IC50 wearing a
    percentile's name.
    """

    presentation_score: Optional[float]
    """Combined binding + processing score (0-1). Higher = more likely presented.

    ``None`` on the approximate path, for the same reason
    ``processing_score`` is: the motif models binding only, so there is no
    combined score to report.

    This one also has to be None rather than approximate, because
    ``neoantigen_predictor`` ranks by ``presentation_score`` if and only if
    EVERY candidate has one (see its ``_rank`` path) and otherwise ranks by
    affinity. The fallback used to return
    ``max(0, 1.0 - ic50 / 50000)`` -- normalised by the 50,000 nM CLAMP
    ceiling while the motif's reachable range tops out at 5,000 nM -- so
    every peptide scored between 0.900 and 0.999, a non-binder included.
    Filling this in therefore did two things at once: it flipped the
    ranking key to a six-valued pseudo-score, and in a mixed list it put
    fallback rows above genuine MHCflurry predictions.
    """

    is_strong_binder: bool
    """IC50 < 50 nM."""

    is_weak_binder: bool
    """IC50 < 500 nM."""

    processing_score: Optional[float] = None
    """How likely the antigen-processing machinery is to deliver this peptide
    to the MHC at all -- proteasomal cleavage and TAP transport -- learned
    from mass-spec eluted ligands, independent of how well it then binds.

    It is what distinguishes a peptide that fails because nothing would ever
    cut it out from one that is produced and simply does not fit the groove,
    and the two call for different things: the first is not a candidate at
    any affinity, the second may be one on another allele.

    It is a property of the peptide, not of the pair. Measured across
    HLA-A*02:01, A*24:02 and B*07:02, the predictor returns the same value
    for a given peptide on all three (NLVPMVATV: 0.5330 on each), because
    cleavage and transport happen before the MHC is involved. So a low
    score rules a peptide out on every allele at once, where a poor
    affinity only rules out the one.

    ``None`` on the approximate path, which models binding only. A motif
    score carries no information about processing, so there is nothing
    honest to put here.
    """

    method: str = "mhcflurry"
    """'mhcflurry' or 'pwm' (fallback)."""

    motif_allele: Optional[str] = None
    """Which allele's binding motif actually produced this score.

    ``None`` on the MHCflurry path, where the prediction is made for the
    allele in ``hla_allele`` and the two cannot differ.

    On the approximate path they CAN differ, and this is the field that
    says so. The motif scorer implements one allele's anchors --
    ``PWM_MOTIF_ALLELE`` -- and used to apply them to whatever allele it
    was handed while copying that allele into ``hla_allele``, so a result
    for HLA-B*07:02 was indistinguishable from one for HLA-A*02:01
    although the same two anchor positions decided both. A reader
    comparing ``hla_allele`` with this field can now tell a
    patient-specific prediction from an allele-agnostic one.
    """

    def to_dict(self) -> Dict[str, Any]:
        return {
            "peptide": self.peptide,
            "hla_allele": self.hla_allele,
            "affinity_nm": round(self.affinity_nm, 2),
            "percentile_rank": (round(self.percentile_rank, 4)
                                if self.percentile_rank is not None else None),
            "presentation_score": (round(self.presentation_score, 6)
                                   if self.presentation_score is not None
                                   else None),
            "processing_score": (round(self.processing_score, 6)
                                 if self.processing_score is not None else None),
            "is_strong_binder": self.is_strong_binder,
            "is_weak_binder": self.is_weak_binder,
            "method": self.method,
            "motif_allele": self.motif_allele,
        }


def predict_binding(
    peptide: str,
    hla_allele: str,
) -> BindingResult:
    """Predict peptide-MHC binding affinity.

    Uses MHCflurry if available, falls back to PWM.

    Args:
        peptide: Peptide sequence (8-14 AA)
        hla_allele: HLA allele (e.g., "HLA-A*02:01" or "HLA-A0201")

    Returns:
        BindingResult with affinity, percentile, and presentation score.
    """
    if is_mhcflurry_available():
        return _predict_mhcflurry(peptide, hla_allele)
    else:
        return _predict_pwm_fallback(peptide, hla_allele)


def predict_binding_batch(
    peptides: List[str],
    hla_alleles: List[str],
) -> List[BindingResult]:
    """Predict binding for multiple peptide-allele pairs.

    MHCflurry is much faster in batch mode (vectorized neural network).

    Args:
        peptides: List of peptide sequences
        hla_alleles: List of HLA alleles (same length as peptides,
                     or single allele applied to all)
    """
    if len(hla_alleles) == 1:
        hla_alleles = hla_alleles * len(peptides)

    if is_mhcflurry_available():
        return _predict_mhcflurry_batch(peptides, hla_alleles)
    else:
        return [_predict_pwm_fallback(p, a) for p, a in zip(peptides, hla_alleles)]


def predict_best_allele(
    peptide: str,
    patient_alleles: List[str],
) -> BindingResult:
    """Find the patient's HLA allele that best presents this peptide.

    Tests all patient alleles and returns the strongest binding.
    """
    if not patient_alleles:
        return _predict_pwm_fallback(peptide, "HLA-A*02:01")

    best = None
    for allele in patient_alleles:
        result = predict_binding(peptide, allele)
        if best is None or result.affinity_nm < best.affinity_nm:
            best = result
    return best


def get_supported_alleles() -> List[str]:
    """Return list of HLA alleles supported by MHCflurry."""
    if is_mhcflurry_available():
        return sorted(get_predictor().supported_alleles)
    return []


# --- MHCflurry implementation ---

def _normalize_allele(allele: str) -> str:
    """Normalize HLA allele to MHCflurry format (e.g., 'HLA-A*02:01').

    MHCflurry 2.x uses the standard IMGT format with asterisk and colon.
    Handles inputs like: HLA-A*02:01, HLA-A0201, A*02:01, A0201.
    """
    import re
    a = allele.replace("HLA-", "")

    # Already has asterisk and colon → just add prefix
    if "*" in a and ":" in a:
        return f"HLA-{a}"

    # Remove existing * and : for re-parsing
    a = a.replace("*", "").replace(":", "")

    # Parse: first letter = locus, then 2+ digit groups
    match = re.match(r"^([ABC])(\d{2})(\d{2,})$", a)
    if match:
        locus, group, protein = match.groups()
        return f"HLA-{locus}*{group}:{protein}"

    # Fallback: return as-is with prefix
    return f"HLA-{a}"


def _predict_mhcflurry(peptide: str, hla_allele: str) -> BindingResult:
    """Predict using MHCflurry neural network."""
    predictor = get_predictor()
    allele = _normalize_allele(hla_allele)

    # Check allele is supported
    if allele not in predictor.supported_alleles:
        logger.debug("Allele %s not supported by MHCflurry, using PWM fallback", allele)
        return _predict_pwm_fallback(peptide, hla_allele)

    try:
        df = predictor.predict(
            peptides=[peptide],
            alleles=[allele],
            verbose=0,
        )
        row = df.iloc[0]

        affinity = float(row.get("affinity", 5000))
        presentation = float(row.get("presentation_score", 0))
        percentile = _presentation_percentile(row)

        return BindingResult(
            peptide=peptide,
            hla_allele=allele,
            affinity_nm=affinity,
            percentile_rank=percentile,
            presentation_score=presentation,
            processing_score=_optional_float(row, "processing_score"),
            is_strong_binder=affinity < 50,
            is_weak_binder=affinity < 500,
            method="mhcflurry",
        )
    except Exception as e:
        logger.warning("MHCflurry prediction failed for %s/%s: %s", peptide, allele, e)
        return _predict_pwm_fallback(peptide, hla_allele)


def _optional_float(row, column: str) -> Optional[float]:
    """``column`` as a float, or None if the predictor did not return it.

    Unlike the percentile, an absent processing score has an honest
    representation -- nothing -- so a miss needs no warning. The caller
    must not substitute a number for it: a presented peptide and one that
    was never produced are different outcomes.
    """
    value = row.get(column)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if value != value else value          # NaN is an absence


#: Reported once if the predictor stops returning the percentile column.
_PERCENTILE_COLUMN_WARNED: List[bool] = []


def _presentation_percentile(row) -> float:
    """The calibrated percentile rank from one prediction row.

    ``Class1PresentationPredictor.predict`` returns, for each peptide:
    peptide, peptide_num, sample_name, affinity, best_allele,
    processing_score, presentation_score, presentation_percentile. The
    percentile is ``presentation_percentile`` -- the rank of this
    peptide's presentation score among random peptides, lower being
    better -- and there is NO ``affinity_percentile`` column.

    The single-peptide path asked for ``affinity_percentile`` and
    defaulted a miss to 50, so with the real predictor loaded it reported
    exactly 50.000 for every peptide, while the batch path beside it read
    the right column. Downstream prefers this number over its own
    affinity-derived estimate precisely because it is meant to be the
    calibrated one, so a constant displaced a value that at least ranked
    correctly. Measured on HLA-A*02:01: 0.019 for NLVPMVATV (16.6 nM),
    0.870 for KLVVVGADGV (110.8 nM), 3.946 for HMTEVVRHC (1386 nM).

    A missing column now says so once rather than resolving to a
    plausible-looking middle value: that is what hid this.
    """
    value = row.get("presentation_percentile")
    if value is None:
        if not _PERCENTILE_COLUMN_WARNED:
            _PERCENTILE_COLUMN_WARNED.append(True)
            logger.warning(
                "MHCflurry returned no 'presentation_percentile' column "
                "(columns: %s); percentile ranks fall back to the coarse "
                "affinity-derived estimate.", list(getattr(row, "index", [])),
            )
        return float("nan")
    return float(value)


def _predict_mhcflurry_batch(
    peptides: List[str],
    hla_alleles: List[str],
) -> List[BindingResult]:
    """Batch prediction using MHCflurry.

    Peptides are grouped by allele and each group submitted in one call.
    That grouping is not an optimisation -- it is the only correct way to
    call this API.

    ``Class1PresentationPredictor.predict(peptides, alleles=[...])`` reads
    ``alleles`` as *one individual's genotype*, and rejects more than six:

        ValueError: When alleles is a list, it must have at most 6
        elements. These alleles are taken to be a genotype for an
        individual, and the strongest prediction across the alleles is
        returned.

    This function used to pass a parallel per-peptide allele list, which
    is a different meaning entirely. It happened to work for six peptides
    or fewer and raised for anything larger -- and the raise was caught,
    logged at warning level, and silently answered with the PWM
    approximation instead. Every caller therefore received PWM numbers
    while `method` on the surviving results, and the predictor's own
    `binding_method`, still said mhcflurry. A real patient never has six
    or fewer peptides, so in practice the neural network was never used.

    Results are matched back by peptide from the returned frame rather
    than by row position, so a reordering upstream cannot pair a peptide
    with another peptide's affinity.
    """
    predictor = get_predictor()
    results: List[Optional[BindingResult]] = [None] * len(peptides)

    # Group the indices we can actually score, by normalised allele.
    by_allele: Dict[str, List[int]] = {}
    for i, (pep, allele) in enumerate(zip(peptides, hla_alleles)):
        normalized = _normalize_allele(allele)
        if normalized in predictor.supported_alleles and 8 <= len(pep) <= 14:
            by_allele.setdefault(normalized, []).append(i)
        else:
            results[i] = _predict_pwm_fallback(pep, allele)

    for allele, indices in by_allele.items():
        group = [peptides[i] for i in indices]
        try:
            df = predictor.predict(
                peptides=list(dict.fromkeys(group)),   # unique, order kept
                alleles=[allele],                      # a genotype of one
                verbose=0,
            )
        except Exception as e:
            logger.warning(
                "MHCflurry batch failed for %s over %d peptides (%s); these "
                "fall back to the PWM approximation.", allele, len(group), e,
            )
            for i in indices:
                results[i] = _predict_pwm_fallback(peptides[i], hla_alleles[i])
            continue

        scored = {
            str(row["peptide"]): row
            for _, row in df.iterrows()
            if "peptide" in df.columns
        }
        for i in indices:
            row = scored.get(peptides[i])
            if row is None:
                results[i] = _predict_pwm_fallback(peptides[i], hla_alleles[i])
                continue
            affinity = float(row.get("affinity", 5000))
            results[i] = BindingResult(
                peptide=peptides[i],
                hla_allele=hla_alleles[i],
                affinity_nm=affinity,
                percentile_rank=_presentation_percentile(row),
                presentation_score=float(row.get("presentation_score", 0)),
                processing_score=_optional_float(row, "processing_score"),
                is_strong_binder=affinity < 50,
                is_weak_binder=affinity < 500,
                method="mhcflurry",
            )

    return [r if r is not None else _predict_pwm_fallback(p, a)
            for r, p, a in zip(results, peptides, hla_alleles)]


# --- PWM fallback ---

#: The ONE allele whose anchor preferences the fallback implements. The
#: P2 and C-terminal rules below are HLA-A*02:01's, as the comment inside
#: the function has always said; nothing in the scorer varies by allele.
PWM_MOTIF_ALLELE = "HLA-A*02:01"

#: The three fixed bonuses the motif can award: P2 anchor, C-terminal
#: anchor, and the hydrophobicity window. Their sum is the best score any
#: peptide can reach, so they set the affinity floor below.
PWM_MAX_SCORE = 3.0 + 3.0 + 0.5

#: The strongest affinity the motif can return, in nM. DERIVED from the
#: scorer rather than retyped, because a hardcoded copy was already wrong
#: by 0.01 when first written. It comes to 52.84 nM, which sits ABOVE the
#: 50 nM strong-binder threshold -- which is why ``is_strong_binder`` is
#: False for every peptide on this path. See the note in the function.
PWM_FLOOR_NM = 5000.0 * _math.exp(-0.7 * PWM_MAX_SCORE)

#: Alleles already warned about, so a 20,000-peptide run logs once each.
_PWM_ALLELE_WARNED: set = set()


def _predict_pwm_fallback(peptide: str, hla_allele: str) -> BindingResult:
    """Approximate motif score. Models ONE allele, and says which.

    Used when MHCflurry is not installed, which on this project's own dev
    machine happens silently: ``./venv`` is python 3.13 and falls back
    here, so a run can produce neoantigens without anyone choosing this
    scorer.

    THE ALLELE IS NOT USED, and that was invisible. The anchors below are
    HLA-A*02:01's -- P2 preferring L/M/I/V/A and the C-terminus preferring
    L/V/I -- and they were applied to whatever allele was passed while
    that allele was copied into ``hla_allele``. A prediction for
    HLA-B*07:02, whose motif prefers proline at P2, came back scored by
    A*02:01's rules and labelled B*07:02. Since the whole point of this
    pipeline is a patient's own HLA type, an allele-independent score
    presented per allele is the one thing it must not do quietly. The
    score is unchanged -- inventing per-allele matrices is not something
    this function can do honestly -- but it now reports
    ``motif_allele=PWM_MOTIF_ALLELE`` and warns once per distinct allele
    it was asked for and could not model.

    ``percentile_rank`` and ``presentation_score`` are None, which is what
    ``neoantigen_predictor`` documents for this path and what the fallback
    was not doing; see those fields for why filling them in changed how
    targets were ranked.

    IT CANNOT CALL A STRONG BINDER. ``score`` takes six values, so
    ``affinity_nm`` does too, and its floor is PWM_FLOOR_NM = 52.8 nM --
    above the 50 nM threshold. ``is_strong_binder`` is therefore False for
    every peptide, so a PWM run reports zero strong binders whatever the
    peptides were. That is a limitation of a three-term motif, not a bug
    to tune away, and it is pinned by a test so it cannot be mistaken for
    a measurement.

    The docstring used to claim "~75% IEDB concordance". That figure is
    not reproducible anywhere in this repository: ``mad/agents.py`` dropped
    it as "a fixed string, not a measurement of this run or of anything
    reproducible in the repo", and it was removed from the validation page
    on 2026-12-02. It is not repeated here.
    """
    import math

    # Simple anchor-based scoring
    score = 0.0

    # Position 2 and C-terminal anchors for HLA-A*02:01
    if len(peptide) >= 9:
        # P2 anchor: L, M, I, V, A preferred
        if peptide[1] in "LMIVA":
            score += 3.0
        # P9 (C-terminal): L, V, I preferred
        if peptide[-1] in "LVI":
            score += 3.0

    # Hydrophobicity
    hydro = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
             "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
             "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
             "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
    avg_hydro = sum(hydro.get(aa, 0) for aa in peptide) / len(peptide)
    if -1.0 < avg_hydro < 2.0:
        score += 0.5

    ic50 = 5000.0 * math.exp(-0.7 * score)
    ic50 = max(1.0, min(50000.0, ic50))

    # Warn once per allele this motif cannot represent. Normalised so that
    # "HLA-A*02:01" and "A*02:01" are not warned about separately.
    requested = (hla_allele or "").replace("HLA-", "").strip()
    if requested and requested != PWM_MOTIF_ALLELE.replace("HLA-", ""):
        if requested not in _PWM_ALLELE_WARNED:
            _PWM_ALLELE_WARNED.add(requested)
            logger.warning(
                "Approximate binding scorer asked for %s but implements only "
                "%s's anchors; this prediction is NOT specific to the "
                "requested allele. Install MHCflurry for per-allele scoring.",
                hla_allele, PWM_MOTIF_ALLELE)

    return BindingResult(
        peptide=peptide,
        hla_allele=hla_allele,
        affinity_nm=ic50,
        # Both None on purpose: see the field docstrings. A rescaled IC50
        # is not a percentile, and a binding-only motif has no combined
        # presentation score.
        percentile_rank=None,
        presentation_score=None,
        # Always False -- ic50 cannot go below PWM_FLOOR_NM (52.8 nM).
        is_strong_binder=ic50 < 50,
        is_weak_binder=ic50 < 500,
        method="pwm_fallback",
        motif_allele=PWM_MOTIF_ALLELE,
    )
