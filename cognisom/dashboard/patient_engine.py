"""Turn a patient's genome into simulation inputs.

The gap this closes
-------------------
Until now every simulated cancer cell carried ``KRAS_G12D``, presented
on a generic three-allele HLA panel, whoever the patient was.
``EngineRunner`` had no way to receive a patient. The genomics pipeline
meanwhile ran end to end on a real genome -- HCC1395 goes from 1,495
variants to two somatic coding drivers, ARID1A p.N218T and NOTCH1
p.L2065Q, typed against that patient's measured HLA -- and stopped short
of the simulation. Personalisation is the platform's central claim, so
this was the most consequential instance of the built-but-never-
connected pattern found so far.

What crosses over
-----------------
* Every somatic coding MISSENSE mutation, not only the drivers.
  Passenger mutations make neoantigens too, and the T cells do not know
  which mutations drove the cancer.
* The patient's HLA class-I alleles, for peptide presentation on the
  cancer cells and for the NK cells' licensing.
* Whether that typing was measured from the patient's reads. The NK
  licensing model refuses an unmeasured typing on purpose, and this
  module does not launder one into looking measured.

What does not, and why
----------------------
Each mutation is checked against the reference protein before it is
handed over, and every one that fails is REPORTED with its reason rather
than dropped. The engine's own presentation step skips a mismatch
silently, which is how a mutation can vanish without anyone knowing:

* nonsense, frameshift and synonymous changes make no canonical
  missense neoantigen (the engine has no path for them yet);
* a protein change whose wild-type residue does not match the reference
  at that position. The synthetic prostate demo's ``AR p.T877A`` is the
  standing example: T877A is the historical numbering, and in the MANE
  Select protein the threonine is at 878, so the reference has F at 877.
  It is reported, not renumbered -- other code keys on "T877A", and a
  silent renumbering would be its own kind of fabrication.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from cognisom.genomics.hla_typer import READ_DERIVED_HLA_METHODS  # noqa: E402

# The HGVS protein-change parser lives in ``genomics.protein_change``
# and is re-exported here, where callers and tests already import it
# from. It used to be DEFINED here, and that was the problem: the
# neoantigen predictor had its own copy whose regex was unanchored at
# the end, so this function refused ``p.A1679Pfs*38`` as a frameshift
# while the predictor cut peptides from it as a missense A1679P. The two
# halves of one demo disagreed about what the tumour presents. One
# definition now, in the package where variants live.
from cognisom.genomics.protein_change import (             # noqa: E402,F401
    AA3_TO_ONE, PROTEIN_CHANGE, one_letter, parse_missense)


#: Genes whose MISSENSE mutation this path reads as blocking
#: castration-induced apoptosis (Westin 1995, PMID 7778676).
#:
#: A STRICT SUBSET of parameter_bridge.CASTRATION_APOPTOSIS_BLOCKERS, and
#: the two it leaves out are left out on purpose. Westin read Bcl-2 and
#: c-myc as OVER-EXPRESSION, and a coding variant is no evidence of that:
#: PatientProfile carries no copy-number and no expression field, and
#: cell_catalog already discloses "gene amplification ... is not
#: modelled; only missense mutations cross from the genome". Reading a
#: BCL2 or MYC point mutation as over-expression would invent the
#: measurement. Measured consequences of getting this wrong, both real in
#: this repo: the synthetic prostate demo's MYC p.S99S is SYNONYMOUS yet
#: carries is_cancer_driver=True (variant_annotator.py:424-428 sets that
#: on gene-symbol membership alone, with no coding check), so a gate
#: reading cancer_driver_mutations would declare a tumour
#: castration-resistant on a silent substitution; and BCL2 is in neither
#: CANCER_DRIVER_GENES nor the entity library, so it can never match.
#:
#: What would reinstate them: a per-gene copy-number or expression field
#: on PatientProfile, carrying a required `source` the way
#: cancer_cell_fraction.CopyState already does.
#: WHY ONLY MISSENSE, and what the truncating case does instead.
#:
#: Westin's assay was immunohistochemistry, and p53 IHC detects a
#: STABILISED protein -- Guedes 2017 (PMID 28446506) validated that assay
#: in prostate specifically "for Detection of TP53 Missense Mutation".
#: A nonsense or frameshift TP53 makes little or no protein, so it reads
#: IHC-NEGATIVE while being functionally dead. Westin's binary would have
#: scored it with the responders.
#:
#: This path does NOT read truncating TP53 as a blocker. Not because the
#: biology says it is not one -- it probably is (Koebel 2016 PMID
#: 27840695; Yemelyanova 2011 PMID 21552211 found 0% staining carried a
#: TP53 mutation in 65% of cases) -- but because no study measures
#: castration-induced apoptosis in truncating-TP53 human tumours, so the
#: direction is an inference, not a measurement. A truncating TP53
#: therefore keeps the labelled population prior.
#:
#: That is only safe because the bridge no longer sets 1.0 on the absence
#: of a blocker. While it did, a truncating TP53 fell through to "every
#: cancer cell dies of castration" -- the exact inversion. The fix in
#: parameter_bridge is what makes leaving this undetermined honest rather
#: than flattering. tests/test_the_patient_genome_reaches_castration_death
#: pins the truncating case, so this paragraph has a reader.
PATIENT_CASTRATION_BLOCKER_GENES = frozenset({"TP53"})


@dataclass
class EngineMutation:
    """One missense mutation the engine can present."""
    gene: str
    aa_change: str          # one-letter, e.g. "N218T"
    label: str              # e.g. "ARID1A_N218T", what a cell carries
    oncogenic: bool


@dataclass
class PatientEngineInputs:
    """What a patient profile contributes to a simulation."""
    patient_id: str
    hla_alleles: List[str]
    hla_measured: bool
    hla_method: str
    mutations: List[EngineMutation] = field(default_factory=list)
    #: (gene, protein change, reason) for every coding variant left out.
    skipped: List[Tuple[str, str, str]] = field(default_factory=list)

    def castration_apoptosis_blockers(self) -> List[str]:
        """This patient's mutations that block castration-induced apoptosis.

        Read off ``mutations`` -- the reference-VALIDATED missense list --
        and not off ``affected_genes`` or ``cancer_driver_mutations``.
        Those two are gene-symbol sets that include synonymous and
        panel-derived calls, so they answer a different question; see
        ``PATIENT_CASTRATION_BLOCKER_GENES`` for what that costs.
        """
        return [m.label for m in self.mutations
                if (m.gene or "").upper() in PATIENT_CASTRATION_BLOCKER_GENES]

    def module_configs(self) -> Dict[str, Dict[str, Any]]:
        """Config fragments for the cellular and immune modules."""
        cellular: Dict[str, Any] = {
            "patient_mutations": [asdict(m) for m in self.mutations],
        }
        # Whether castration can kill this patient's cancer cells, rather
        # than a population average standing in for him.
        #
        # This is the only place a patient's genome reaches cell DEATH.
        # The mechanism, its citation and its engine-level behaviour have
        # all existed and been tested since the bridge was written: what
        # was missing is that the bridge only ever fires off a stored
        # SimulationScenario's gene_ids, and no patient flow builds one.
        # Every patient therefore got the same labelled population prior
        # (a third of cancer cells AR-dependent) whatever his genome said.
        #
        # ONLY the blocked branch is set, for the reason the bridge now
        # records: finding a blocker is a positive result, not finding one
        # is the absence of a measurement, and 1.0 is the most flattering
        # value the parameter can take.
        #
        # Deliberately NOT routed through ParameterBridge, though it holds
        # the same rule: _map_genes_to_params applies GENE_SPECIFIC_PARAM_MAP
        # in the same function, so handing it this patient's genes would
        # also switch on six UNSOURCED division times (TP53 8.0 h, MYC
        # 6.0 h, PTEN 9.0 h, RB1 9.0 h, EGFR 8.0 h, KRAS 7.0 h). The
        # one-line reuse is a trap; one shared gene SET, two call sites.
        if self.castration_apoptosis_blockers():
            cellular["ar_dependent_fraction"] = 0.0
        immune: Dict[str, Any] = {}
        # A cell transformed mid-run joins this patient's tumour; it must
        # not acquire the historical KRAS G12D the patient does not have.
        molecular: Dict[str, Any] = {"default_transform_driver": None}
        if self.hla_alleles:
            # Presentation scores each distinct allele once; a homozygous
            # typing such as HCC1395's lists every allele twice. NK
            # licensing gets the diploid list, where copy number can matter.
            cellular["hla_alleles"] = list(dict.fromkeys(self.hla_alleles))
            immune["patient_hla"] = list(self.hla_alleles)
            immune["patient_hla_measured"] = bool(self.hla_measured)
        return {"cellular": cellular, "immune": immune, "molecular": molecular}

    def summary(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "hla_alleles": list(self.hla_alleles),
            "hla_measured": self.hla_measured,
            "hla_method": self.hla_method,
            "mutations": [m.label for m in self.mutations],
            "castration_apoptosis_blockers": self.castration_apoptosis_blockers(),
            "skipped": [f"{g} {c}: {r}" for g, c, r in self.skipped],
        }


def _reference_proteins():
    from cognisom.genomics.gene_protein_mapper import BUILTIN_PROTEINS
    return BUILTIN_PROTEINS


def engine_inputs(profile: Any) -> PatientEngineInputs:
    """Map a ``PatientProfile`` onto engine inputs, reporting every skip.

    Reads ``coding_variants`` (the somatic coding variants the profile
    builder kept), ``cancer_driver_mutations`` to flag drivers, and the
    HLA fields. Duplicates of the same gene and change collapse to one.
    """
    proteins = _reference_proteins()
    drivers = {(getattr(v, "gene", None), getattr(v, "protein_change", None))
               for v in (getattr(profile, "cancer_driver_mutations", None) or [])}

    method = str(getattr(profile, "hla_typing_method", "unknown"))
    out = PatientEngineInputs(
        patient_id=str(getattr(profile, "patient_id", "anonymous")),
        hla_alleles=list(getattr(profile, "hla_alleles", None) or []),
        # The NK licensing model's own standard: a typing determined from
        # the patient's reads. hla_is_patient_specific alone is not
        # enough: it also covers the invented demo profiles, which are
        # specific to a synthetic patient but were never measured.
        hla_measured=method in READ_DERIVED_HLA_METHODS,
        hla_method=method,
    )

    seen = set()
    for variant in _iter_variants(getattr(profile, "coding_variants", None)):
        gene = getattr(variant, "gene", None)
        change = getattr(variant, "protein_change", None) or ""
        if not gene:
            out.skipped.append(("?", change, "no gene symbol"))
            continue
        parsed = parse_missense(change)
        if parsed is None:
            consequence = getattr(variant, "consequence", None) or "not missense"
            out.skipped.append((gene, change, f"{consequence}: no canonical "
                                              "missense neoantigen"))
            continue
        wild, position, mutant = parsed
        info = proteins.get(gene.upper())
        if info is None:
            out.skipped.append((gene, change, "gene not in the reference proteome"))
            continue
        sequence = info.sequence
        if position > len(sequence):
            out.skipped.append((gene, change, f"position {position} is past the "
                                              f"protein's {len(sequence)} residues"))
            continue
        # DELIBERATELY the canonical numbering only, NOT
        # ``resolve_for_wildtype``. This function differs from the
        # neoantigen predictor on purpose, and the difference is not an
        # inconsistency to tidy up:
        #
        #   * the predictor emits a PEPTIDE. All that matters is cutting
        #     the window at the residue the call means, so it resolves a
        #     call in either AR numbering convention -- see
        #     ProteinInfo.resolve_for_wildtype.
        #   * this emits an IDENTITY LABEL ("AR_T877A") that other code
        #     string-matches. Accepting a historically numbered call here
        #     would mean either labelling it 877 while the residue is
        #     878, or relabelling it and breaking every match. Both are
        #     fabrication, so a historically numbered AR call is REPORTED
        #     as a skip instead -- see
        #     test_the_ar_hotspot_is_reported_not_silently_renumbered.
        #
        # I changed this to the shared resolution and that test caught
        # it. The canonical-numbering call this demo actually needs
        # (SU2C's AR F877L) already matches at offset 0 and crosses here
        # unchanged; it was only the PREDICTOR that refused it.
        if sequence[position - 1] != wild:
            out.skipped.append((
                gene, change,
                f"reference has {sequence[position - 1]} at {position}, not "
                f"{wild} -- likely a different numbering or transcript"))
            continue
        aa_change = f"{wild}{position}{mutant}"
        key = (gene.upper(), aa_change)
        if key in seen:
            continue
        seen.add(key)
        out.mutations.append(EngineMutation(
            gene=gene.upper(),
            aa_change=aa_change,
            label=f"{gene.upper()}_{aa_change}",
            oncogenic=(gene, change) in drivers,
        ))
    return out


def _iter_variants(variants: Optional[Iterable[Any]]):
    return list(variants or [])
