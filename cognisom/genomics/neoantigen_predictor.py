"""
Neoantigen Predictor
====================

Predict tumor neoantigens by modeling peptide-MHC class I binding affinity.

For each cancer driver mutation, this module:
1. Applies the mutation to the wild-type protein sequence
2. Generates overlapping peptides around the mutation site
3. Scores binding affinity to each of the patient's HLA alleles
4. Ranks neoantigens by predicted immunogenicity

The binding affinity model uses a position-weight matrix (PWM) approach
based on known anchor residue preferences for common HLA alleles.
For clinical use, this should be replaced with MHCflurry or NetMHCpan.

References:
- NetMHCpan 4.1 (Reynisson et al., NAR 2020)
- MHCflurry 2.0 (O'Donnell et al., Cell Systems 2020)
- OmniNeo (multi-omics neoantigen pipeline)
"""

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .cancer_cell_fraction import (
    CancerCellFraction,
    SampleCopyProfile,
    clonality_label,
)
from .gene_protein_mapper import GeneProteinMapper, ProteinInfo
from .hla_typer import HLA_BINDING_PROPERTIES
from .vcf_parser import Variant
from .protein_change import PROTEIN_CHANGE, one_letter

logger = logging.getLogger(__name__)

#: The twenty canonical amino acids. A substitution is only representable on
#: the missense path when both residues are among these; `X`, `*` and the
#: ambiguity codes are not residues that can be written into a peptide.
_CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class _CachedBinding:
    """One scored peptide-allele pair, with everything the scorer returned.

    `percentile_rank` and `presentation_score` are None on the approximate
    position-weight-matrix path, which produces neither. Callers must treat
    None as "this scorer does not provide it" rather than substituting a
    value, so that an approximate run is never reported as a calibrated one.
    """

    affinity_nm: float
    percentile_rank: Optional[float] = None
    presentation_score: Optional[float] = None
    processing_score: Optional[float] = None
    method: str = "unknown"

# Amino acid hydrophobicity index (Kyte-Doolittle scale)
# Used to estimate peptide properties relevant to MHC binding
HYDROPHOBICITY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Amino acid classes for anchor residue matching
AA_CLASSES = {
    "hydrophobic": {"A", "V", "L", "I", "M", "F", "W", "P"},
    "aromatic": {"F", "Y", "W"},
    "positive": {"R", "K", "H"},
    "negative": {"D", "E"},
    "small": {"G", "A", "S", "T"},
    "polar": {"S", "T", "N", "Q", "C", "Y"},
}


@dataclass
class Neoantigen:
    """A predicted tumor neoantigen.

    Represents a mutant peptide predicted to bind to the patient's
    MHC class I molecules, making it a potential target for
    T-cell recognition and immunotherapy.
    """
    peptide: str                    # Mutant peptide sequence (8-11 AA)
    wild_type_peptide: str          # Corresponding wild-type peptide
    source_gene: str                # Gene containing the mutation
    mutation: str                   # Mutation string (e.g., "R248W")
    protein_change: str             # Full protein change (e.g., "p.R248W")
    mutation_position_in_peptide: int  # 0-indexed position of mutation in peptide
    peptide_length: int             # Length of peptide

    # MHC binding predictions
    best_hla_allele: str            # Best-binding HLA allele
    binding_affinity_nm: float      # Predicted IC50 in nanomolar
    percentile_rank: float          # Rank among random peptides (0-100, lower=better)
    presentation_score: Optional[float] = None
    """Scorer's combined binding-and-processing score (0-1, higher = more
    likely presented). None when the scorer does not produce one, which is
    the case on the approximate position-weight-matrix path."""
    processing_score: Optional[float] = None
    """How likely this peptide is to be produced and delivered to the MHC
    at all -- proteasomal cleavage and TAP transport -- separately from how
    well it then binds.

    A candidate rejected on affinity may still be worth a look on another
    allele; one that would never be cut out of the protein is not a
    candidate at any affinity -- the score is a property of the peptide
    and comes back the same on every allele. None on the approximate
    path."""
    all_allele_scores: Dict[str, float] = field(default_factory=dict)

    # Classification
    is_strong_binder: bool = False  # < 50 nM
    is_weak_binder: bool = False    # < 500 nM
    binding_level: str = "non-binder"  # "strong", "weak", "non-binder"

    # Immunogenicity features
    agretopicity: float = 0.0       # Ratio of mutant/WT binding (>1 = better)
    foreignness: float = 0.0        # Sequence dissimilarity to self-proteome
    variant_allele_frequency: Optional[float] = None
    """Fraction of tumour reads carrying the variant, from the caller.

    Parsed by the VCF reader and used in somatic classification; carried
    here so ranking and downstream selection can see it. A low frequency
    marks a variant that is subclonal, poorly covered, or an artifact --
    a target present in a minority of tumour cells is a poor vaccine
    candidate however well its peptide binds.
    """

    expression_level: Optional[str] = None
    """Transcript abundance for the source gene. None until RNA is
    quantified: the pipeline aligns RNA but runs no quantifier, so there
    is nothing to populate this from. It previously defaulted to the
    string "high", which every record asserted regardless of data."""

    clonality: Optional[str] = None
    """``"subclonal"``, ``"possibly clonal"``, or None.

    Filled only when ``predict`` was given a ``SampleCopyProfile`` with a
    purity and a copy state for this gene; otherwise None, because
    allele frequency alone does not determine it. There is deliberately
    no plain ``"clonal"`` value: bulk sequencing of one sample rarely
    proves a variant is in every cancer cell, and this field used to
    default to that string for every record. See
    ``genomics/cancer_cell_fraction.py``."""

    cancer_cell_fraction: Optional[CancerCellFraction] = None
    """The interval bounding what share of cancer cells carry this
    variant, when purity and local copy number were supplied. Never a
    point estimate: from bulk reads the carrier fraction and the mutant
    copies per carrier only enter as their product.

    This is the quantity the engine's own experiment found decides the
    outcome of targeting a peptide, so a candidate list without it is
    ranked on presentation alone."""

    # Vaccine design
    vaccine_priority: int = 0       # 1=highest priority
    include_in_vaccine: bool = False

    # Which scorer produced binding_affinity_nm. Travels with the record so
    # a PWM estimate is never mistaken downstream for a neural-network
    # prediction -- the PWM is quantised to a handful of IC50 values and
    # its best achievable score sits above the 50 nM strong-binder cut.
    binding_method: str = "unknown"

    def to_dict(self) -> Dict:
        """Serialize to JSON-safe dict."""
        return {
            "peptide": self.peptide,
            "wild_type_peptide": self.wild_type_peptide,
            "source_gene": self.source_gene,
            "mutation": self.mutation,
            "protein_change": self.protein_change,
            "peptide_length": self.peptide_length,
            "best_hla_allele": self.best_hla_allele,
            "binding_affinity_nm": round(self.binding_affinity_nm, 1),
            "percentile_rank": round(self.percentile_rank, 2),
            "binding_level": self.binding_level,
            "is_strong_binder": self.is_strong_binder,
            "agretopicity": round(self.agretopicity, 2),
            "foreignness": round(self.foreignness, 2),
            "variant_allele_frequency": (
                round(self.variant_allele_frequency, 4)
                if self.variant_allele_frequency is not None else None
            ),
            "clonality": self.clonality,
            "cancer_cell_fraction": (
                self.cancer_cell_fraction.as_dict()
                if self.cancer_cell_fraction is not None else None
            ),
            "vaccine_priority": self.vaccine_priority,
            "include_in_vaccine": self.include_in_vaccine,
            "binding_method": self.binding_method,
            "all_allele_scores": {
                k: round(v, 1) for k, v in self.all_allele_scores.items()
            },
        }


@dataclass
class PredictionDiagnostics:
    """Why variants did not yield neoantigens.

    Every one of these was previously a bare ``continue``. An empty
    neoantigen list is ambiguous on its own -- "this tumor has no
    presentable mutations" and "we could not evaluate these mutations"
    look identical, and only the first is a biological finding. These
    counters make the difference legible.
    """
    variants_considered: int = 0
    variants_yielding_peptides: int = 0

    skipped_no_gene: int = 0
    skipped_no_protein_sequence: int = 0
    skipped_no_protein_change: int = 0
    # Frameshift, nonsense, splice and complex changes: the substitution
    # regex only matches simple missense.
    skipped_not_missense: int = 0
    # Residue lies past the end of a truncated reference sequence.
    skipped_position_not_covered: int = 0
    # Reference has a different residue than the variant claims, so the
    # numbering does not correspond to this sequence.
    skipped_wildtype_mismatch: int = 0

    genes_with_partial_reference: List[str] = field(default_factory=list)
    mismatch_details: List[str] = field(default_factory=list)

    # The batched binding path was abandoned and scoring fell back to one
    # MHCflurry call per peptide-allele pair. The answers are still
    # correct -- it is the same scorer -- but it is the difference between
    # seconds and many minutes, and _warm_binding_cache's own docstring
    # records that this loop once blew a 120 s test timeout.
    #
    # Recorded because a `logger.warning` is not observable: the only
    # symptom is time, so the failure surfaces as SOME OTHER test timing
    # out, which is how it cost a day of bisecting CI on 2026-12-07. A
    # degradation that changes how long an answer takes, and nothing
    # about the answer, needs a counter for the same reason the skip
    # counters above exist.
    batch_scoring_fell_back: bool = False
    batch_scoring_failure: Optional[str] = None

    variants_with_a_cell_fraction: int = 0
    """How many variants a cancer-cell fraction could be computed for.

    Zero while no ``SampleCopyProfile`` is passed, which is the default.
    Read it beside ``variants_considered``: a candidate list where this
    is zero carries no coverage information at all, however good its
    binding predictions are."""

    cell_fraction_unavailable_reason: str = ""
    """Why no fraction was computed, when none was. Distinguishes "no
    sample profile was passed" from "the profile had no purity" from
    "no copy state covered these genes"."""

    ranking_basis: str = ""
    """Which quantity put the candidate list in the order it is in:
    ``presentation_score`` when the trained scorer supplied one for every
    candidate, otherwise ``affinity_nm``. The two are not interchangeable,
    so a caller comparing two runs' top candidates needs to know which
    ordering it is looking at."""

    @property
    def total_skipped(self) -> int:
        return (self.skipped_no_gene + self.skipped_no_protein_sequence
                + self.skipped_no_protein_change + self.skipped_not_missense
                + self.skipped_position_not_covered
                + self.skipped_wildtype_mismatch)

    def to_dict(self) -> Dict:
        return {
            "variants_considered": self.variants_considered,
            "variants_yielding_peptides": self.variants_yielding_peptides,
            "total_skipped": self.total_skipped,
            "skipped_no_gene": self.skipped_no_gene,
            "skipped_no_protein_sequence": self.skipped_no_protein_sequence,
            "skipped_no_protein_change": self.skipped_no_protein_change,
            "skipped_not_missense": self.skipped_not_missense,
            "skipped_position_not_covered": self.skipped_position_not_covered,
            "skipped_wildtype_mismatch": self.skipped_wildtype_mismatch,
            "genes_with_partial_reference": sorted(
                set(self.genes_with_partial_reference)
            ),
            "mismatch_details": self.mismatch_details,
            "batch_scoring_fell_back": self.batch_scoring_fell_back,
            "batch_scoring_failure": self.batch_scoring_failure,
        }


class NeoantigenPredictor:
    """Predict neoantigens from cancer mutations and HLA alleles.

    Implements a simplified MHC-I binding prediction model based on
    anchor residue preferences and peptide properties. For clinical
    applications, integrate MHCflurry or NetMHCpan.

    Example:
        predictor = NeoantigenPredictor()
        neoantigens = predictor.predict(
            cancer_mutations=profile.cancer_driver_mutations,
            affected_proteins=profile.affected_proteins,
            hla_alleles=["HLA-A*02:01", "HLA-A*24:02", "HLA-B*07:02"],
        )

        for neo in neoantigens[:5]:
            print(f"{neo.source_gene} {neo.mutation}: {neo.peptide} "
                  f"→ {neo.best_hla_allele} ({neo.binding_affinity_nm:.0f} nM)")
    """

    def __init__(self):
        self.mapper = GeneProteinMapper()
        # Records which scorer actually produced the affinities, so callers
        # and reports can distinguish a real prediction from a PWM estimate.
        self._binding_method: str = "unknown"
        self.diagnostics = PredictionDiagnostics()
        # (peptide, allele) -> IC50, filled by one batched call per run.
        # Keyed on (peptide, allele). Holds the whole prediction, not just the
        # affinity: the trained scorer also returns a calibrated percentile
        # rank and a presentation score, and both were previously computed and
        # thrown away, leaving ranking to run on raw IC50 with a four-valued
        # step function standing in for the percentile.
        self._binding_cache: Dict[Tuple[str, str], "_CachedBinding"] = {}

    @staticmethod
    def _calibrated(value):
        """``value`` unless it is absent or NaN, in which case None.

        Downstream prefers a stored percentile over its own
        affinity-derived estimate, and tests that preference with
        ``is not None``. A NaN passes that test and then propagates
        through every comparison as False, so an uncalibrated value would
        quietly displace the estimate that at least ranks correctly.
        """
        if value is None:
            return None
        try:
            return None if math.isnan(float(value)) else float(value)
        except (TypeError, ValueError):
            return None

    def _warm_binding_cache(self, peptides: Sequence[str],
                            hla_alleles: Sequence[str]) -> None:
        """Score every peptide-allele pair up front, in one call.

        MHCflurry is a neural network: the per-invocation overhead dwarfs
        the marginal cost of another peptide, so scoring pairs one at a
        time is the difference between seconds and many minutes. The
        scoring loop below asks for one pair at a time, which was
        tolerable only while the PWM fallback -- pure arithmetic -- was
        what ran. Once a real reference proteome made most variants yield
        peptides, and MHCflurry was the scorer, the same loop took long
        enough to blow a 120s test timeout.

        Failures here are not fatal: a miss just falls through to the
        single-peptide path, which reports its own errors.
        """
        pairs = [(p, a) for p in dict.fromkeys(peptides) for a in hla_alleles
                 if (p, a) not in self._binding_cache]
        if not pairs:
            return

        from .mhcflurry_binding import (
            MHCflurryUnavailableError,
            is_mhcflurry_available,
            predict_binding_batch,
        )
        if not is_mhcflurry_available():
            # PWM path is cheap; no benefit to batching, and this keeps
            # the fallback's per-peptide warnings intact.
            return

        try:
            results = predict_binding_batch([p for p, _ in pairs],
                                            [a for _, a in pairs])
        except MHCflurryUnavailableError:
            raise
        except Exception as e:
            logger.warning(
                "Batch binding prediction failed (%s); falling back to "
                "per-peptide scoring.", e,
            )
            self.diagnostics.batch_scoring_fell_back = True
            self.diagnostics.batch_scoring_failure = (
                f"{type(e).__name__}: {e}")
            return

        if len(results) != len(pairs):
            logger.warning(
                "Batch scorer returned %d results for %d pairs; discarding "
                "the batch rather than pairing peptides with other "
                "peptides' affinities.", len(results), len(pairs),
            )
            self.diagnostics.batch_scoring_fell_back = True
            self.diagnostics.batch_scoring_failure = (
                f"batch returned {len(results)} results for "
                f"{len(pairs)} pairs")
            return

        methods = set()
        for (peptide, allele), result in zip(pairs, results):
            method = getattr(result, "method", "unknown")
            # Keep the calibrated percentile and the presentation score only
            # where the trained scorer produced them. The approximate path
            # reports placeholder values for both, and carrying those forward
            # as if they were calibrated is how an approximation comes to be
            # read as a neural-network prediction.
            trained = method == "mhcflurry"
            self._binding_cache[(peptide, allele)] = _CachedBinding(
                affinity_nm=result.affinity_nm,
                percentile_rank=(
                    self._calibrated(getattr(result, "percentile_rank", None))
                    if trained else None
                ),
                presentation_score=(
                    self._calibrated(getattr(result, "presentation_score", None))
                    if trained else None
                ),
                processing_score=(
                    self._calibrated(getattr(result, "processing_score", None))
                    if trained else None
                ),
                method=method,
            )
            methods.add(method)

        # Report the scorer that actually produced these numbers, not the
        # one that was asked for. The batch path can fall back per allele,
        # and labelling that mhcflurry is how PWM affinities came to be
        # reported as neural-network predictions.
        if methods == {"mhcflurry"}:
            self._binding_method = "mhcflurry-2.0.6"
        elif "mhcflurry" in methods:
            self._binding_method = "mixed-mhcflurry-pwm"
            logger.warning(
                "Some peptides fell back to the PWM approximation; "
                "affinities in this run are not uniformly comparable."
            )
        else:
            self._binding_method = "pwm-fallback"

    @property
    def binding_method(self) -> str:
        """Scorer used for the most recent prediction.

        One of ``"mhcflurry-2.0.6"``, ``"pwm-fallback"``, or ``"unknown"``
        before any prediction has run. Surface this anywhere affinities are
        displayed or exported.
        """
        return self._binding_method

    def predict(
        self,
        cancer_mutations: List[Variant],
        affected_proteins: Dict[str, ProteinInfo],
        hla_alleles: List[str],
        peptide_lengths: Optional[List[int]] = None,
        max_neoantigens: int = 50,
        sample: Optional[SampleCopyProfile] = None,
    ) -> List[Neoantigen]:
        """Predict neoantigens from mutations and HLA alleles.

        Args:
            cancer_mutations: Variants identified as cancer drivers.
            affected_proteins: Dict of gene → ProteinInfo with sequences.
            hla_alleles: Patient HLA alleles (e.g., ["HLA-A*02:01", ...]).
            peptide_lengths: Peptide lengths to consider (default [8, 9, 10, 11]).
            max_neoantigens: Maximum neoantigens to return.
            sample: The sequenced sample's purity and local copy number.
                When given, each record carries a cancer-cell fraction
                interval and a clonality label; when omitted, both stay
                None and the list is ranked on presentation alone.
                Omitting it changes nothing else about the result.

        Returns:
            Neoantigen objects, best first. Ranked on the trained scorer's
            presentation score where it supplied one for every candidate,
            and on binding affinity where it did not --
            ``diagnostics.ranking_basis`` says which, and the two are not
            interchangeable. The order decides which survive
            ``max_neoantigens``, so it is not only a presentation detail.
        """
        if peptide_lengths is None:
            peptide_lengths = [8, 9, 10, 11]

        all_neoantigens: List[Neoantigen] = []
        # (gene, mutation, protein_change, windows, variant) awaiting
        # scoring. The variant travels in the tuple because the second
        # pass needs its allele frequency and its copy state, and it is
        # NOT in scope there: reading the loop variable from the first
        # pass gave every record in the run the LAST variant's allele
        # frequency, which also silently reordered candidates through
        # the ranking tie-break. Measured and fixed 2026-11-27; pinned
        # by tests/test_each_record_carries_its_own_variant.py.
        pending: List[Tuple[str, str, str, List, Variant]] = []
        diag = PredictionDiagnostics()
        self.diagnostics = diag
        if sample is None:
            diag.cell_fraction_unavailable_reason = (
                "no SampleCopyProfile was passed, so no variant's share of "
                "the cancer cells is known")
        elif sample.purity is None:
            diag.cell_fraction_unavailable_reason = (
                "the sample profile carries no purity estimate")
        elif not sample.copy_states:
            diag.cell_fraction_unavailable_reason = (
                "the sample profile carries no copy states")

        for variant in cancer_mutations:
            diag.variants_considered += 1

            gene = variant.gene
            if not gene:
                diag.skipped_no_gene += 1
                continue

            protein = affected_proteins.get(gene)
            if not protein or not protein.sequence:
                diag.skipped_no_protein_sequence += 1
                continue

            mutation_str = variant.protein_change
            if not mutation_str:
                diag.skipped_no_protein_change += 1
                continue

            # Parse mutation
            clean_mut = mutation_str.replace("p.", "").strip()
            # Through the SHARED parser. This was
            # ``re.match(r"([A-Z])(\d+)([A-Z])", clean_mut)`` -- not
            # anchored at the end -- so every ``fs``, ``del``, ``ins``
            # and ``dup`` suffix was silently discarded and the variant
            # was mistaken for a substitution. On the SU2C prostate
            # patient that cut peptides from three frameshifts, two of
            # which scored among the six strongest binders in the whole
            # profile: 9-mers built as if a frameshift at residue 1679
            # replaced one residue instead of everything after it. A
            # frameshift is a real and often rich neoantigen source, but
            # it needs the novel downstream frame, which this repository
            # does not derive -- so the honest result is this refusal.
            match = PROTEIN_CHANGE.match(clean_mut)
            if not match:
                # Frameshift, nonsense, splice, complex. These can be real
                # neoantigen sources -- frameshifts especially -- but the
                # substitution path cannot represent them, so they are
                # counted rather than dropped.
                diag.skipped_not_missense += 1
                continue

            # ``one_letter`` because the shared pattern also admits VEP's
            # three-letter codes (``p.Asn218Thr``). The old local regex
            # could not match those at all -- ``([A-Z])(\d+)`` needs a
            # digit straight after the first letter -- so they were
            # silently counted as "not missense". They now resolve, which
            # is a gain and not a behaviour change for either demo
            # callset: both write one-letter HGVSp.
            wt_aa = one_letter(match.group(1))
            pos = int(match.group(2))  # 1-indexed
            mut_aa = one_letter(match.group(3))

            # `[A-Z]` matches more than the twenty residues. `X` (unknown or
            # frameshifted product) and `B`/`Z`/`J`/`U`/`O` (ambiguity and
            # non-standard codes) all pass the regex, and an upstream
            # annotator that writes `p.R248X` for a frameshift would otherwise
            # be treated as a missense to "X" -- yielding peptides containing a
            # literal X while this counter recorded nothing. Count those as the
            # variant class they are rather than fabricating a substitution.
            if wt_aa not in _CANONICAL_AA or mut_aa not in _CANONICAL_AA:
                diag.skipped_not_missense += 1
                continue

            if getattr(protein, "is_partial", False):
                diag.genes_with_partial_reference.append(gene)

            # The residue must actually exist in the reference we hold.
            # Several built-in sequences are excerpts, and a window past
            # their end silently produced zero peptides.
            if not protein.covers_position(pos):
                diag.skipped_position_not_covered += 1
                logger.warning(
                    "%s %s: residue %d is beyond the %d aa reference held "
                    "for %s (true length %d). No peptides generated.",
                    gene, clean_mut, pos, len(protein.sequence), gene,
                    protein.length,
                )
                continue

            # The reference residue must match what the variant claims.
            # Otherwise the numbering does not correspond to this sequence
            # and every peptide built here would carry a substitution at a
            # residue the protein does not have.
            #
            # `resolve_for_wildtype` tries the gene's curated numbering
            # offset and then the canonical numbering, so a call reported
            # in either convention resolves instead of being refused. AR
            # is the live case and it is not hypothetical: the literature
            # hotspot is F876L and the SU2C cohort reports the same
            # residue as F877L. A single fixed offset refuses one of them.
            resolved = protein.resolve_for_wildtype(pos, wt_aa)
            if resolved is None:
                diag.skipped_wildtype_mismatch += 1
                detail = (
                    f"{gene} {clean_mut}: reference has "
                    f"{protein.residue_at(pos)} at position {pos}, not "
                    f"{wt_aa} (tried both the curated numbering offset "
                    f"{protein.numbering_offset:+d} and the canonical "
                    f"numbering)"
                )
                diag.mismatch_details.append(detail)
                logger.warning("%s. No peptides generated.", detail)
                continue
            resolved_index, _offset_used = resolved

            # Generate mutant and WT peptides around the mutation site.
            # Nothing is scored yet: every peptide in the whole run is
            # collected first so the binding predictions can be made in a
            # single batched call -- see _warm_binding_cache.
            # The index the wild-type residue was actually FOUND at, not
            # the one the curated offset predicts: for a call in the
            # canonical numbering those differ, and cutting the window at
            # the predicted index would centre every peptide one residue
            # away from the substitution.
            windows = [
                (pep_len, self._generate_peptides(
                    protein.sequence, resolved_index,
                    wt_aa, mut_aa, pep_len))
                for pep_len in peptide_lengths
            ]
            pending.append((gene, clean_mut, mutation_str, windows, variant))

        # One batched prediction for the entire run.
        self._warm_binding_cache(
            [peptide
             for _, _, _, windows, _ in pending
             for _, peps in windows
             for triple in peps
             for peptide in triple[:2]],
            hla_alleles,
        )

        for gene, clean_mut, mutation_str, windows, variant in pending:
            before = len(all_neoantigens)

            # Once per variant, not once per peptide: every peptide from
            # one mutation is carried by exactly the same cells.
            variant_af = getattr(variant, "tumor_af", None)
            ccf = None
            if sample is not None:
                ccf = sample.fraction_for_gene(
                    gene, variant_af,
                    alt_count=getattr(variant, "tumor_alt_count", None),
                    depth=getattr(variant, "tumor_depth", None),
                )
                if ccf is not None:
                    diag.variants_with_a_cell_fraction += 1
            variant_clonality = clonality_label(ccf)

            for pep_len, peptides in windows:
                for mut_pep, wt_pep, mut_pos_in_pep in peptides:
                    # Score binding to each HLA allele
                    allele_scores = {}
                    for allele in hla_alleles:
                        score = self._predict_binding(mut_pep, allele)
                        allele_scores[allele] = score

                    if not allele_scores:
                        continue

                    # Best allele
                    best_allele = min(allele_scores, key=allele_scores.get)
                    best_affinity = allele_scores[best_allele]

                    # Score WT peptide for agretopicity
                    wt_affinity = self._predict_binding(wt_pep, best_allele)
                    agretopicity = wt_affinity / max(best_affinity, 1.0)

                    # Foreignness: how different is the mutant from WT
                    foreignness = self._compute_foreignness(mut_pep, wt_pep)

                    # Classification
                    is_strong = best_affinity < 50
                    is_weak = best_affinity < 500
                    if is_strong:
                        level = "strong"
                    elif is_weak:
                        level = "weak"
                    else:
                        level = "non-binder"

                    # Prefer the scorer's own calibrated percentile and
                    # presentation score. Only fall back to the coarse
                    # affinity-derived estimate when the scorer did not
                    # supply one, which is the approximate path.
                    scored = self._binding_cache.get((mut_pep, best_allele))
                    presentation_score = scored.presentation_score if scored else None
                    processing_score = scored.processing_score if scored else None
                    if scored is not None and scored.percentile_rank is not None:
                        percentile = scored.percentile_rank
                    else:
                        percentile = self._affinity_to_percentile(best_affinity)

                    neo = Neoantigen(
                        peptide=mut_pep,
                        wild_type_peptide=wt_pep,
                        source_gene=gene,
                        mutation=clean_mut,
                        protein_change=mutation_str,
                        mutation_position_in_peptide=mut_pos_in_pep,
                        peptide_length=pep_len,
                        best_hla_allele=best_allele,
                        binding_affinity_nm=best_affinity,
                        percentile_rank=percentile,
                        presentation_score=presentation_score,
                        processing_score=processing_score,
                        all_allele_scores=allele_scores,
                        is_strong_binder=is_strong,
                        is_weak_binder=is_weak,
                        binding_level=level,
                        agretopicity=agretopicity,
                        foreignness=foreignness,
                        variant_allele_frequency=variant_af,
                        clonality=variant_clonality,
                        cancer_cell_fraction=ccf,
                        binding_method=self._binding_method,
                    )
                    all_neoantigens.append(neo)

            if len(all_neoantigens) > before:
                diag.variants_yielding_peptides += 1

        # Rank on the presentation score where there is one, and only
        # fall back to raw affinity where there is not.
        #
        # Raw IC50 is not comparable across alleles: the same nanomolar
        # figure is a good binder for one allele's groove and a poor one
        # for another's, so ordering a mixed-allele list by it ranks the
        # alleles as much as the peptides. The trained scorer's
        # presentation score is on one scale for all of them, and it also
        # folds in whether the peptide would be produced at all, which
        # affinity cannot see -- a tight binder nothing ever cuts out of
        # the protein is not a candidate. MHCflurry's own documentation
        # recommends it over affinity for exactly this purpose.
        #
        # The fallback is the previous behaviour, unchanged, for the
        # approximate path, which produces no presentation score. Mixing
        # the two orderings in one list would be meaningless, so this is
        # all-or-nothing and the basis is recorded either way.
        by_presentation = bool(all_neoantigens) and all(
            n.presentation_score is not None for n in all_neoantigens
        )
        diag.ranking_basis = (
            "presentation_score" if by_presentation else "affinity_nm"
        )

        # The allele frequency only breaks ties -- and the PWM scorer
        # quantises affinity to a handful of values, so ties are common
        # there. Among equally good candidates, prefer the variant present
        # in more of the tumour; records without a frequency sort last
        # rather than first.
        def _rank(n):
            primary = (-n.presentation_score if by_presentation
                       else n.binding_affinity_nm)
            return (
                primary,
                -(n.variant_allele_frequency
                  if n.variant_allele_frequency is not None else -1.0),
            )

        all_neoantigens.sort(key=_rank)

        # Remove duplicates (same peptide, same allele)
        seen = set()
        unique = []
        for neo in all_neoantigens:
            key = (neo.peptide, neo.best_hla_allele)
            if key not in seen:
                seen.add(key)
                unique.append(neo)

        # Assign vaccine priority
        unique = unique[:max_neoantigens]
        for i, neo in enumerate(unique):
            neo.vaccine_priority = i + 1
            # Top 20 binders with agretopicity >= 1 are vaccine candidates
            neo.include_in_vaccine = (
                i < 20 and
                neo.is_weak_binder and
                neo.agretopicity >= 1.0
            )

        n_strong = sum(1 for n in unique if n.is_strong_binder)
        n_weak = sum(1 for n in unique if n.is_weak_binder and not n.is_strong_binder)
        n_vaccine = sum(1 for n in unique if n.include_in_vaccine)
        logger.info(
            f"Predicted {len(unique)} neoantigens: "
            f"{n_strong} strong, {n_weak} weak binders, "
            f"{n_vaccine} vaccine candidates "
            f"[scorer={self._binding_method}]"
        )
        if diag.total_skipped:
            logger.warning(
                "%d of %d variants yielded no peptides "
                "(not_missense=%d, position_not_covered=%d, "
                "wildtype_mismatch=%d, no_protein_sequence=%d, "
                "no_protein_change=%d, no_gene=%d). These are coverage "
                "gaps, not evidence of a low neoantigen burden.",
                diag.total_skipped, diag.variants_considered,
                diag.skipped_not_missense, diag.skipped_position_not_covered,
                diag.skipped_wildtype_mismatch,
                diag.skipped_no_protein_sequence,
                diag.skipped_no_protein_change, diag.skipped_no_gene,
            )
        return unique

    def _generate_peptides(
        self,
        sequence: str,
        mut_pos: int,
        wt_aa: str,
        mut_aa: str,
        peptide_length: int,
    ) -> List[Tuple[str, str, int]]:
        """Generate overlapping mutant/WT peptide pairs around a mutation.

        Args:
            sequence: Full protein sequence.
            mut_pos: 1-indexed mutation position.
            wt_aa: Wild-type amino acid.
            mut_aa: Mutant amino acid.
            peptide_length: Length of peptides to generate.

        Returns:
            List of (mutant_peptide, wt_peptide, mutation_position_in_peptide).
        """
        idx = mut_pos - 1  # Convert to 0-indexed
        seq_len = len(sequence)
        peptides = []

        # Generate all windows that contain the mutation position
        for start in range(max(0, idx - peptide_length + 1),
                           min(idx + 1, seq_len - peptide_length + 1)):
            end = start + peptide_length
            if end > seq_len:
                break

            wt_pep = sequence[start:end]
            mut_pos_in_pep = idx - start

            # Apply mutation
            pep_list = list(wt_pep)
            if mut_pos_in_pep < len(pep_list):
                pep_list[mut_pos_in_pep] = mut_aa
            mut_pep = "".join(pep_list)

            peptides.append((mut_pep, wt_pep, mut_pos_in_pep))

        return peptides

    def _predict_binding(self, peptide: str, hla_allele: str) -> float:
        """Predict peptide-MHC binding affinity (IC50 in nM).

        Uses MHCflurry 2.0 when available (>95% accuracy, 300+ alleles).
        Falls back to simplified position-weight matrix if MHCflurry
        is not installed.

        Args:
            peptide: Peptide sequence (8-11 AA).
            hla_allele: HLA allele (e.g., "HLA-A*02:01").

        Returns:
            Predicted IC50 in nanomolar (lower = stronger binding).
        """
        cached = self._binding_cache.get((peptide, hla_allele))
        if cached is not None:
            return cached.affinity_nm

        # Try MHCflurry first (production-grade).
        # MHCflurryUnavailableError is deliberately NOT caught: it means the
        # real predictor is missing and the operator has not opted in to the
        # approximate PWM scorer. Swallowing it here is what allowed the
        # fallback to run unnoticed in production.
        from .mhcflurry_binding import (
            predict_binding,
            is_mhcflurry_available,
            MHCflurryUnavailableError,
        )
        if is_mhcflurry_available():
            try:
                result = predict_binding(peptide, hla_allele)
                self._binding_method = "mhcflurry-2.0.6"
                # Remember it. This read the cache and never filled it, so
                # every repeat of a (peptide, allele) pair paid another
                # network invocation -- and in a simulation the same
                # mutation's peptides are re-scored on every cell on every
                # step. Only the trained scorer's percentile and
                # presentation score are kept; the approximate path reports
                # placeholders for both, and storing those as if calibrated
                # is how an approximation comes to be read as a prediction.
                method = getattr(result, "method", "unknown")
                trained = method == "mhcflurry"
                self._binding_cache[(peptide, hla_allele)] = _CachedBinding(
                    affinity_nm=result.affinity_nm,
                    percentile_rank=(
                        self._calibrated(getattr(result, "percentile_rank", None))
                        if trained else None),
                    presentation_score=(
                        self._calibrated(getattr(result, "presentation_score", None))
                        if trained else None),
                    processing_score=(
                        self._calibrated(getattr(result, "processing_score", None))
                        if trained else None),
                    method=method,
                )
                return result.affinity_nm
            except MHCflurryUnavailableError:
                raise
            except Exception as e:
                logger.warning(
                    "MHCflurry prediction failed for %s/%s (%s); using PWM "
                    "estimate for this peptide.", peptide, hla_allele, e
                )

        self._binding_method = "pwm-fallback"
        # Normalize allele format
        if not hla_allele.startswith("HLA-"):
            hla_allele = f"HLA-{hla_allele}"

        props = HLA_BINDING_PROPERTIES.get(hla_allele)
        if not props:
            # Unknown allele — return moderate affinity estimate
            return 5000.0

        # Check peptide length compatibility
        if len(peptide) not in props.get("peptide_lengths", [9]):
            return 50000.0  # Very weak binding for wrong length

        # Score based on anchor residues
        score = 0.0
        anchor_positions = props.get("anchor_positions", {})

        for pos, preferred_aas in anchor_positions.items():
            aa_idx = pos - 1  # Convert to 0-indexed
            if aa_idx < 0:
                aa_idx = len(peptide) + aa_idx  # Handle C-terminal
            if aa_idx < len(peptide):
                aa = peptide[aa_idx]
                if aa in preferred_aas:
                    score += 3.0  # Strong anchor match
                elif aa in self._get_similar_aas(preferred_aas):
                    score += 1.5  # Similar amino acid
                else:
                    score -= 1.0  # Anchor mismatch

        # Peptide composition features
        hydro_score = sum(HYDROPHOBICITY.get(aa, 0) for aa in peptide) / len(peptide)
        if -1.0 < hydro_score < 2.0:
            score += 0.5  # Moderate hydrophobicity is favorable

        # Penalize charged residues at position 1
        if peptide[0] in ("D", "E", "K", "R"):
            score -= 0.5

        # Convert score to IC50 (nM)
        # Higher score → lower IC50 (better binding)
        # Base IC50 = 5000 nM, each score point halves it
        ic50 = 5000.0 * math.exp(-0.7 * score)

        # Clamp to reasonable range
        return max(1.0, min(50000.0, ic50))

    def _get_similar_aas(self, preferred: List[str]) -> set:
        """Get amino acids similar to the preferred set."""
        similar = set()
        for aa in preferred:
            for cls_name, cls_members in AA_CLASSES.items():
                if aa in cls_members:
                    similar.update(cls_members)
        return similar - set(preferred)

    def _compute_foreignness(self, mutant: str, wildtype: str) -> float:
        """Compute sequence foreignness of mutant vs wild-type peptide.

        Higher values indicate the mutant is more "foreign" to the
        immune system, which correlates with better T-cell recognition.

        Returns:
            Foreignness score (0-1).
        """
        if len(mutant) != len(wildtype):
            return 0.5

        # Count differences and weight by chemical dissimilarity
        total_diff = 0.0
        for m_aa, w_aa in zip(mutant, wildtype):
            if m_aa != w_aa:
                # Chemical dissimilarity
                m_hydro = HYDROPHOBICITY.get(m_aa, 0)
                w_hydro = HYDROPHOBICITY.get(w_aa, 0)
                diff = abs(m_hydro - w_hydro) / 9.0  # Normalize by max range
                total_diff += 0.3 + 0.7 * diff  # Base + chemical distance

        return min(1.0, total_diff)

    @staticmethod
    def _affinity_to_percentile(affinity_nm: float) -> float:
        """Convert IC50 (nM) to approximate percentile rank.

        Percentile rank represents what fraction of random peptides
        bind as well or better. Lower = more exceptional binder.
        """
        if affinity_nm < 50:
            return 0.5
        elif affinity_nm < 500:
            return 2.0
        elif affinity_nm < 5000:
            return 10.0
        else:
            return 50.0

    @staticmethod
    def get_vaccine_candidates(neoantigens: List[Neoantigen]) -> List[Neoantigen]:
        """Filter neoantigens to those suitable for vaccine inclusion.

        Selection criteria:
        - Weak or strong binder (< 500 nM)
        - Agretopicity > 1.0 (mutant binds better than WT)
        - Prioritize diversity across genes
        """
        return [n for n in neoantigens if n.include_in_vaccine]

    @staticmethod
    def summary(neoantigens: List[Neoantigen]) -> Dict:
        """Generate summary statistics for predicted neoantigens.

        ``mean_agretopicity`` is None when nothing bound, and
        ``mean_agretopicity_n`` says how many records it was averaged
        over. It used to be a mean over the binders divided by
        ``max(1, <binder count>)``, so a run in which no peptide bound
        reported 0.0 -- the mean of an empty set, printed as a
        measurement. Measured on this repo's own code, forcing the
        approximate scorer, one missense in a poly-basic 30-mer on
        HLA-A*02:01: 38 records, every one of them carrying a real
        agretopicity of exactly 1.0, summarised as
        ``mean_agretopicity: 0.0``. The same shape on the trained
        scorer (mhcflurry-2.0.6), KRAS p.G12D against HLA-B*07:02: 38
        records whose real agretopicities run 0.147 to 1.621 and average
        0.934, again summarised as 0.0.

        0.0 is not a neutral default. This field is
        ``wt_affinity / mutant_affinity`` (see ``Neoantigen``), so
        higher means the mutant binds better than self and 0.0 is the
        far end of the range -- it reads as "every candidate is bound
        far worse than the wild type", the strongest available claim
        that the patient has nothing worth vaccinating against. Note
        that the external TESLA feature of the same name is the
        reciprocal convention; the sign of the error depends on which
        one the reader has in mind, and both readings are wrong here
        because nothing was measured.

        ``mean_agretopicity_n`` is the mean's own denominator, which is
        NOT the ``weak_binders`` column: ``is_weak_binder`` is set on
        strong binders too, while ``weak_binders`` counts only those
        that are weak and not strong. The denominator is
        ``strong_binders + weak_binders``.
        """
        if not neoantigens:
            # The same keys as the populated branch, so a caller can read
            # any of them on either. This branch used to omit four of
            # them, so ``summary([])["mean_agretopicity"]`` raised
            # KeyError. ``best_affinity_nm`` is None here for the same
            # reason the mean is: the minimum of an empty set is not a
            # number, and the key existed only because the early return
            # kept ``min()`` from raising.
            return {
                "total": 0, "strong_binders": 0, "weak_binders": 0,
                "non_binders": 0,
                "vaccine_candidates": 0, "genes_with_neoantigens": [],
                "best_affinity_nm": None,
                "mean_agretopicity": None, "mean_agretopicity_n": 0,
                "alleles_with_binders": [],
            }

        # The population is the binders. Agretopicity compares a mutant
        # with its wild type at one allele; for a peptide that binds
        # nothing it compares two non-events, which is why non-binders
        # are excluded -- not an oversight, but it does mean this number
        # is silent about them, and when there are none the honest
        # answer is None rather than a number.
        binders = [n for n in neoantigens if n.is_weak_binder]

        return {
            "total": len(neoantigens),
            "strong_binders": sum(1 for n in neoantigens if n.is_strong_binder),
            "weak_binders": sum(
                1 for n in neoantigens
                if n.is_weak_binder and not n.is_strong_binder
            ),
            "non_binders": sum(
                1 for n in neoantigens if not n.is_weak_binder
            ),
            "vaccine_candidates": sum(
                1 for n in neoantigens if n.include_in_vaccine
            ),
            "genes_with_neoantigens": sorted(set(
                n.source_gene for n in neoantigens if n.is_weak_binder
            )),
            "best_affinity_nm": min(n.binding_affinity_nm for n in neoantigens),
            # Same arithmetic as before wherever there is anything to
            # average -- the addends are summed in the same order, so a
            # genuine result is bit-identical -- and None where the
            # floored denominator used to manufacture a zero.
            "mean_agretopicity": (
                sum(n.agretopicity for n in binders) / len(binders)
                if binders else None
            ),
            "mean_agretopicity_n": len(binders),
            "alleles_with_binders": sorted(set(
                n.best_hla_allele for n in neoantigens if n.is_weak_binder
            )),
        }
