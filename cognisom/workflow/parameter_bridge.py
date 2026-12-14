"""
Parameter Bridge
=================

Resolves entity-driven SimulationScenarios into concrete module config dicts
that EngineRunner can consume. This is the critical translation layer between
the enriched entity database and the simulation engine.

Resolution priority (lowest → highest):
    1. Baseline defaults (from SCENARIOS["Baseline"])
    2. ParameterSet entities (grouped by module field)
    3. Gene-derived parameters (oncogene/tumor_suppressor → rate overrides)
    4. Drug-derived parameters (mechanism → inhibition constants)
    5. Scenario initial_cell_counts / initial_field_values

Usage:
    from cognisom.workflow.parameter_bridge import ParameterBridge

    bridge = ParameterBridge(store)
    module_configs = bridge.resolve_scenario(scenario)
    # module_configs is Dict[str, Dict[str, Any]] ready for EngineRunner
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from cognisom.library.models import (
    BioEntity,
    CellTypeEntity,
    Drug,
    Gene,
    ParameterSet,
    Protein,
    SimulationScenario,
)
from cognisom.library.store import EntityStore

log = logging.getLogger(__name__)


# ── Module Parameter Schema ────────────────────────────────────────────
# Documents valid parameter names per module for validation and debugging.

MODULE_PARAM_SCHEMA: Dict[str, Dict[str, type]] = {
    "cellular": {
        "n_normal_cells": int, "n_cancer_cells": int,
        "division_time_normal": float, "division_time_cancer": float,
        "glucose_consumption": float, "glucose_consumption_cancer": float,
        # Initial layout: 'ring' (the historical one) or 'slab'. 'slab'
        # reads its geometry from tissue_slab.SLAB_SPEC, overridable
        # per-parameter through 'slab'.
        "seeding": str, "slab": dict,
        # 'asynchronous' (default) or 'synchronous' initial cycle phase,
        # and the seed of the generator that staggers it.
        "initial_cell_cycle": str, "cell_cycle_seed": int,
    },
    "immune": {
        "n_t_cells": int, "n_nk_cells": int, "n_macrophages": int,
        "patrol_speed": float, "kill_probability": float,
        # Per-lineage patrol speed in um/min, outranking the library;
        # library_params=False stops the module reading the library.
        "lineage_patrol_speed": dict, "library_params": bool,
        # Per-lineage mean contact durations in minutes, outranking the
        # library: contact to the target's death, and contact to release.
        "lethal_contact_minutes": dict, "nonlethal_contact_minutes": dict,
        # The knobs that actually reach each arm. checkpoint_block and
        # costimulation drive the T-cell Hill rule (and, for
        # checkpoint_block, the macrophage PD-1 gate); the two
        # per-lineage kill probabilities replaced the single flat
        # kill_probability that NK cells and macrophages shared.
        "checkpoint_block": float, "costimulation": float,
        "nk_kill_probability": float,
        "macrophage_kill_probability": float,
        "patient_id": str, "patient_hla": list,
        # Infiltrate scatter: 'window' (the historical one) or 'slab'.
        "seeding": str, "slab": dict,
    },
    "vascular": {
        "n_capillaries": int, "arterial_O2": float,
        "arterial_glucose": float, "exchange_rate": float,
        # Network layout: 'radial' (the historical one) or 'slab'.
        # 'slab' ignores n_capillaries -- see VascularModule.__init__.
        "layout": str, "slab": dict,
    },
    "lymphatic": {
        "n_vessels": int, "drainage_rate": float,
        "metastasis_probability": float, "immune_trafficking_rate": float,
    },
    "molecular": {
        "transcription_rate": float, "translation_rate": float,
        "exosome_release_rate": float, "mutation_rate": float,
    },
    "spatial": {
        "grid_size": tuple, "resolution": float, "update_interval": float,
    },
    "epigenetic": {
        "methylation_rate": float, "demethylation_rate": float,
        "histone_mod_rate": float, "cancer_hypermethylation": bool,
        "hypoxia_methylation": bool,
    },
    "circadian": {
        "coupling_strength": float, "amplitude": float, "enable_gating": bool,
    },
    "morphogen": {
        "tissue_size": tuple, "enable_fate_determination": bool,
    },
    "ode": {
        "system": str, "n_cells": int, "method": str,
        "rtol": float, "atol": float, "heterogeneity": float,
    },
    "bngl": {
        "model": str, "method": str, "max_species": int,
        "ode_rtol": float, "ode_atol": float,
    },
    "hybrid": {
        "system": str, "n_cells": int, "threshold": float,
        "repartition_interval": int, "ode_method": str, "heterogeneity": float,
    },
    "smoldyn": {
        "system": str, "domain_size": tuple, "max_particles": int,
        "boundary": str, "species_counts": dict, "diffusion_coefficients": dict,
    },
}

# Baseline defaults (mirrors engine_runner.SCENARIOS["Baseline"])
BASELINE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "cellular": {"n_normal_cells": 80, "n_cancer_cells": 10},
    "immune": {"n_t_cells": 12, "n_nk_cells": 8, "n_macrophages": 6},
    "vascular": {"n_capillaries": 8},
    "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.001},
    "molecular": {},
    "spatial": {},
    "epigenetic": {},
    "circadian": {},
    "morphogen": {},
}


# ── Drug-to-Parameter Mapping ──────────────────────────────────────────

# Maps (drug_class, mechanism_keyword) → module parameter overrides.
# Fallback: uses drug_class alone if mechanism doesn't match.

DRUG_CLASS_PARAM_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "anti_androgen": {
        # k_bind 10.0 (down from the factory 100) is kept for the legacy
        # ODEModule path, and it is INERT there: the AR-DHT complex is
        # supply-bound, not affinity-bound, so cutting the association
        # rate even 100-fold moves the steady-state complex by 0.1% and
        # PSA not at all (measured; see ARSignalingModule's note). It
        # stays only because removing a parameter that reaches a system
        # is a separate change from making the drug work.
        "ode": {"system": "ar_signaling", "k_bind": 10.0},
        # What actually blocks the drug's target: the transcriptional
        # output of the complex, which is where two of enzalutamide's
        # three mechanisms act (nuclear translocation and DNA binding --
        # Tran 2009, PMID 19359544; the library's own AR entry says the
        # same). 0.9 at therapeutic exposure is an ESTIMATE: the papers
        # characterise the mechanism, not a fraction.
        "ar_signaling": {"ar_transcriptional_block": 0.9},
        # The scripted slowdown stays for a run with no AR module. With
        # the module on, the slowdown is computed from AR signalling and
        # this is the weaker of the two, so it does not double-count --
        # measured in test_an_antiandrogen_acts_downstream.
        "cellular": {"division_time_cancer": 18.0},
    },
    "chemotherapy": {
        "cellular": {"division_time_cancer": 24.0, "glucose_consumption_cancer": 0.8},
    },
    # kill_probability was read by NK cells and macrophages only, so
    # every checkpoint-inhibitor mapping below used to boost innate
    # killing and leave the T-cell loop -- the target of the drug --
    # untouched. checkpoint_block is the parameter tcell_kill actually
    # reads, and it now also relieves the macrophage PD-1 gate.
    "immunotherapy": {
        "immune": {"n_t_cells": 30, "checkpoint_block": 1.0},
    },
    "checkpoint_inhibitor": {
        "immune": {
            "n_t_cells": 30, "n_nk_cells": 15, "checkpoint_block": 1.0,
        },
    },
    "parp_inhibitor": {
        "cellular": {"division_time_cancer": 20.0},
        "molecular": {"mutation_rate": 0.01},
    },
    "kinase_inhibitor": {
        "molecular": {"transcription_rate": 0.5},
        "cellular": {"division_time_cancer": 16.0},
    },
    "anti_cytokine": {
        "immune": {"kill_probability": 0.6},
    },
    "tlr_agonist": {
        # TLR agonism acts on the myeloid compartment, so it names the
        # macrophage lineage rather than raising every lineage at once.
        "immune": {"n_macrophages": 12, "macrophage_kill_probability": 0.9},
    },
}


def normalize_lookup_key(raw: str) -> str:
    """Normalize a free-text entity attribute into a lookup-table key.

    Drug classes arrive from curation as free text ("Anti-androgen",
    "checkpoint inhibitor"), so both the table keys and the query are
    folded to lowercase with separators as underscores.

    This exists as a named function because the two sides drifted:
    ``_map_drugs_to_params`` normalized hyphens to underscores while two
    table keys were still written with hyphens, so "anti-androgen" and
    "anti-cytokine" could never match. For a prostate platform that
    silently disabled the entire anti-androgen class -- enzalutamide and
    friends were rescued only by the AR target map, and abiraterone,
    whose target is CYP17A1, resolved to nothing at all.
    """
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def _assert_keys_reachable() -> None:
    """Fail at import if any lookup key cannot be matched by a query.

    A key that does not survive the normalization its own lookup site
    applies is dead weight: nothing the caller passes can ever equal it.

    The two table families use different conventions, and both are
    checked against the transform their own call site performs. Drug
    classes are free text folded by ``normalize_lookup_key``; gene
    symbols and drug targets are matched with ``.upper()``.
    """
    unreachable = [
        k for k in DRUG_CLASS_PARAM_MAP if k != normalize_lookup_key(k)
    ]
    if unreachable:
        raise ValueError(
            f"DRUG_CLASS_PARAM_MAP has keys no lookup can match: "
            f"{unreachable}. Keys must be lowercase with underscores -- "
            f"see normalize_lookup_key."
        )

    for table_name, table in (
        ("DRUG_TARGET_PARAM_MAP", DRUG_TARGET_PARAM_MAP),
        ("GENE_SPECIFIC_PARAM_MAP", GENE_SPECIFIC_PARAM_MAP),
    ):
        bad = [k for k in table if k != k.upper()]
        if bad:
            raise ValueError(
                f"{table_name} has keys no lookup can match: {bad}. "
                f"Gene symbols are matched with .upper() and must be "
                f"written uppercase."
            )

# Target-based overrides: if drug.targets contains these genes, apply these params
DRUG_TARGET_PARAM_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "AR": {
        "ode": {"system": "ar_signaling", "k_bind": 10.0},
    },
    "PDCD1": {  # PD-1
        "immune": {"n_t_cells": 30, "checkpoint_block": 1.0},
    },
    "CD274": {  # PD-L1
        "immune": {"n_t_cells": 25, "checkpoint_block": 0.9},
    },
    "CTLA4": {
        # CTLA-4 blockade restores CD28 access to CD80/CD86, so the knob
        # is costimulation, not the PD-1 term. Default costimulation is
        # 0.6 (a costim-poor tumour side), and ipilimumab raising it is
        # the mechanism; it was setting kill_probability, which neither
        # T cells nor the checkpoint path ever read.
        "immune": {"n_t_cells": 28, "costimulation": 1.0},
    },
    "BRCA1": {
        "molecular": {"mutation_rate": 0.005},
    },
    "BRCA2": {
        "molecular": {"mutation_rate": 0.005},
    },
    "VEGFA": {
        "vascular": {"n_capillaries": 4, "exchange_rate": 0.5},
    },
    "ERBB2": {  # HER2
        "cellular": {"division_time_cancer": 8.0},
        "molecular": {"transcription_rate": 2.0},
    },
}


# ── Gene-to-Parameter Mapping ──────────────────────────────────────────

GENE_TYPE_PARAM_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "oncogene": {
        "molecular": {"transcription_rate": 1.5},
        "cellular": {"division_time_cancer": 10.0},
    },
    "tumor_suppressor": {
        # When a tumor suppressor is listed in a scenario, it may be
        # mutated/lost — model this as reduced constraint on growth
        "cellular": {"division_time_cancer": 8.0},
        "molecular": {"mutation_rate": 0.005},
    },
}

# Specific gene overrides (highest priority gene-level mapping)
GENE_SPECIFIC_PARAM_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "AR": {
        "ode": {"system": "ar_signaling"},
    },
    "TP53": {
        "cellular": {"division_time_cancer": 8.0},
        "molecular": {"mutation_rate": 0.008},
    },
    "MYC": {
        "molecular": {"transcription_rate": 2.0},
        "cellular": {"division_time_cancer": 6.0},
    },
    "PTEN": {
        "cellular": {"division_time_cancer": 9.0},
    },
    "RB1": {
        "cellular": {"division_time_cancer": 9.0},
    },
    "EGFR": {
        "molecular": {"transcription_rate": 1.8},
        "cellular": {"division_time_cancer": 8.0},
    },
    "KRAS": {
        "molecular": {"transcription_rate": 1.5},
        "cellular": {"division_time_cancer": 7.0},
    },
}


# ── The genome decides the castration response ─────────────────────────
#
# Westin, Stattin, Damber and Bergh 1995 (Am J Pathol 146:1368, PMID
# 7778676): 18 tumours biopsied before and seven days after castration.
# The six whose apoptotic index rose were, in the abstract's own words,
# "negative for p53, c-myc, and Bcl-2 OR contained only few Bcl-2- or
# c-myc-positive tumor cells before therapy"; all 12 in which it did not
# rise were "immunopositive for at least one" marker. That sentence is
# DISJUNCTIVE and this file used to quote only its first half, which
# turned a matter of staining DEGREE into a binary presence test. The
# direction is the paper's; the threshold is not -- the same group's 1998
# follow-up counted tumours positive at under 5% of cells.
#
# So a tumour carrying a blocker is one that slows under castration but
# does not die of it. A TP53 mutation is read as p53 positivity (missense
# stabilises the protein IHC sees; Guedes 2017, PMID 28446506, validated
# exactly that assay in prostate). BCL2 and MYC are read as their
# OVER-EXPRESSION -- which no coding variant evidences, so on the routes
# that exist those two members are effectively dead: BCL2 is in neither
# CANCER_DRIVER_GENES nor the entity library.
#
# NOT SETTLED, and deliberately left so: the same four authors' larger
# follow-up (PMID 9484828, n=28) found "immunoreactivity for bcl-2, p53,
# bax and Fas was not differential according to response". This is a 1995
# result its own authors did not reproduce. It is wired because the
# direction is sourced and the magnitudes are labelled estimates; it must
# not be presented anywhere as settled.
CASTRATION_APOPTOSIS_BLOCKERS = frozenset({"TP53", "BCL2", "MYC"})

# Receptor variants that turn a named anti-androgen into an AGONIST, so
# the drug feeds the tumour instead of starving it. Keys are the variant
# in both numberings in use; values are drug names, lower case.
#   T877A (LNCaP; T878A in the current numbering): hydroxyflutamide,
#   nilutamide and cyproterone acetate activate it; bicalutamide (ICI
#   176334) does not -- Veldscholte et al. 1990 (PMID 2260966) and 1992
#   (PMID 1540595).
#   F876L (F877L): enzalutamide and ARN-509 (apalutamide) become
#   agonists -- Joseph et al. 2013 (PMID 23779130).
#
# WHAT IS DELIBERATELY ABSENT from the F876L set is as load-bearing as
# what is in it. Darolutamide (ODM-201) is NOT an agonist on this
# receptor: Moilanen et al. 2015, Sci Rep 5:12007 (PMID 26137992, open
# access) ran all of them side by side in U2-OS transactivation assays
# and found that "the F876L substitution in AR switched enzalutamide and
# ARN-509 from antagonists to agonists", while "only ODM-201 and its
# main metabolite ORM-15341 functioned as full antagonists for all
# tested mutant ARs". The switch is a property of the bisaryl-
# thiohydantoins, not of AR blockade, so darolutamide keeps the class
# blockade on an F876L patient -- and that is the one clinically useful
# thing this path says: there is a drug this patient can still be given.
#
# Moilanen also reports an agonism this table does NOT yet carry:
# bicalutamide is agonistic on AR W741L. Neither bicalutamide nor W741L
# is anywhere else in this codebase, and an entry whose drug the library
# does not hold is an unreachable key -- the exact silent no-op that hid
# the inert anti-androgen class. So it is recorded here and not added.
AR_AGONIST_ON_VARIANT: Dict[str, frozenset] = {
    "T877A": frozenset({"flutamide", "hydroxyflutamide", "nilutamide",
                        "cyproterone", "cyproterone acetate"}),
    "F876L": frozenset({"enzalutamide", "apalutamide", "arn-509"}),
}
AR_AGONIST_ON_VARIANT["T878A"] = AR_AGONIST_ON_VARIANT["T877A"]
AR_AGONIST_ON_VARIANT["F877L"] = AR_AGONIST_ON_VARIANT["F876L"]

#: What the drug does to AR transcription when it is an AGONIST on this
#: patient's receptor, as a multiple of the untreated baseline.
#:
#: 3.05 is MEASURED: Balbas et al., eLife 2013;2:e00499, PMID 23580326,
#: open access. One AR-dependent reporter, geometric-mean fluorescence,
#: vehicle baselines matching within 1% so the rows compare directly --
#: wild-type AR under enzalutamide 66.4/348 = 0.191 of baseline, F876L
#: under enzalutamide 1051/345 = 3.05. It is PARTIAL agonism: 1051/1699
#: is 62% of what DHT achieves in the same assay, so this must not be
#: modelled as "enzalutamide becomes androgen".
#:
#: Carried as one number because the engine's AR module takes one factor;
#: the suppressed case keeps its own ESTIMATE (block 0.9 -> activity 0.1)
#: rather than adopting Balbas's 0.191, because changing it would move
#: every pinned castration number and is a separate decision. The two
#: therefore come from different sources, which is why the agonist figure
#: is expressed against the UNTREATED baseline -- a quantity Balbas
#: measures directly -- and not as a ratio to the suppressed case.
AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY: float = 3.05
AR_AGONIST_ACTIVITY_SOURCE: str = (
    "Balbas 2013 PMID 23580326 (eLife, open access), AR-dependent EGFP "
    "reporter: F876L + enzalutamide 1051 vs vehicle 345 = 3.05x baseline, "
    "62% of the DHT maximum (partial agonist)")


def anti_androgen_is_agonist(drug_name: str, variant_labels: List[str]) -> Optional[str]:
    """The AR variant that makes ``drug_name`` an agonist, or None."""
    name = (drug_name or "").strip().lower()
    for label in variant_labels or []:
        gene, _, change = label.partition(":")
        if gene.upper() != "AR":
            continue
        if name in AR_AGONIST_ON_VARIANT.get(change.upper(), frozenset()):
            return change.upper()
    return None


def variant_labels_of(scenario) -> List[str]:
    return [t[len("variant:"):] for t in (getattr(scenario, "tags", None) or [])
            if isinstance(t, str) and t.startswith("variant:")]


# Runs at import: an unreachable lookup key is a silent no-op, which is
# how the anti-androgen class went undetected.
_assert_keys_reachable()


# ── ParameterBridge ────────────────────────────────────────────────────

class ParameterBridge:
    """Resolves entity-driven SimulationScenarios into simulation module configs.

    This bridge connects the enriched entity database to the simulation engine
    by translating ParameterSet entities, Gene properties, Drug mechanisms,
    and initial conditions into the flat config dicts that each simulation
    module expects.
    """

    #: Why a drug was not applied as its class says, from the last resolve.
    last_notes: List[str]

    def __init__(self, store: EntityStore):
        self._store = store

    def resolve_scenario(
        self,
        scenario: SimulationScenario,
        include_defaults: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Resolve a SimulationScenario into module_configs for EngineRunner.

        Args:
            scenario: A SimulationScenario entity with parameter_set_ids,
                      gene_ids, drug_ids, cell_type_ids, initial conditions.
            include_defaults: If True, start from BASELINE_DEFAULTS.

        Returns:
            Dict mapping module name → parameter dict.
            Ready to pass as ``overrides`` to EngineRunner.
        """
        self.last_notes = []
        variant_labels = variant_labels_of(scenario)
        layers: List[Dict[str, Dict[str, Any]]] = []

        # Layer 1: Baseline defaults
        if include_defaults:
            layers.append(deepcopy(BASELINE_DEFAULTS))

        # Layer 2: ParameterSet entities
        if scenario.parameter_set_ids:
            ps_configs = self._resolve_parameter_sets(scenario.parameter_set_ids)
            if ps_configs:
                layers.append(ps_configs)

        # Layer 3: Gene-derived parameters
        if scenario.gene_ids:
            gene_configs = self._map_genes_to_params(scenario.gene_ids)
            if gene_configs:
                layers.append(gene_configs)

        # Layer 4: Drug-derived parameters
        if scenario.drug_ids:
            drug_configs = self._map_drugs_to_params(scenario.drug_ids, variant_labels)
            if drug_configs:
                layers.append(drug_configs)

        # Layer 5: Scenario initial conditions
        condition_configs = self._map_initial_conditions(
            scenario.initial_cell_counts,
            scenario.initial_field_values,
        )
        if condition_configs:
            layers.append(condition_configs)

        # Merge all layers (later layers override earlier)
        result = self._merge_configs(*layers)

        # Apply grid/resolution from scenario if set
        if scenario.grid_shape and scenario.grid_shape != [200, 200, 100]:
            result.setdefault("spatial", {})["grid_size"] = tuple(scenario.grid_shape)
        if scenario.resolution_um and scenario.resolution_um != 10.0:
            result.setdefault("spatial", {})["resolution"] = scenario.resolution_um

        log.info(
            "Resolved scenario %s: %d modules configured",
            scenario.name or scenario.entity_id,
            sum(1 for v in result.values() if v),
        )
        return result

    # ── Layer resolvers ────────────────────────────────────────────────

    def _resolve_parameter_sets(
        self, param_set_ids: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Load ParameterSet entities and group by module."""
        configs: Dict[str, Dict[str, Any]] = {}

        for ps_id in param_set_ids:
            entity = self._store.get_entity(ps_id)
            if not isinstance(entity, ParameterSet):
                log.warning("ParameterSet %s not found or wrong type", ps_id)
                continue

            # Validate ranges
            violations = entity.validate_ranges()
            if violations:
                log.warning(
                    "ParameterSet %s (%s) has range violations: %s",
                    ps_id, entity.name, violations,
                )

            module = entity.module or "ode"  # default to ODE if unspecified
            configs.setdefault(module, {}).update(entity.parameters)

            log.debug(
                "Loaded ParameterSet %s for module=%s: %d params",
                entity.name, module, len(entity.parameters),
            )

        return configs

    def _map_drugs_to_params(
        self, drug_ids: List[str], variant_labels: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Convert Drug entities to simulation parameters."""
        configs: Dict[str, Dict[str, Any]] = {}

        for drug_id in drug_ids:
            entity = self._store.get_entity(drug_id)
            if not isinstance(entity, Drug):
                log.warning("Drug entity %s not found", drug_id)
                continue

            drug_name = entity.name
            drug_class = normalize_lookup_key(entity.drug_class or "")
            mechanism = (entity.mechanism or "").lower()

            # A receptor variant can turn this drug into an agonist; then
            # neither the target mapping nor the class blockade may be
            # applied, and the run should say so rather than quietly
            # treating the patient. Checked before every strategy.
            agonist_on = (anti_androgen_is_agonist(drug_name, variant_labels or [])
                          if (drug_class == "anti_androgen" or "AR" in
                              [str(x).upper() for x in (entity.targets or [])]) else None)
            if agonist_on:
                # It USED TO stop here: the blockade was skipped and the
                # patient simulated as untreated. That was safe but
                # wrong in a way that mattered -- the drug does not do
                # nothing to this patient, it drives the receptor it was
                # meant to block, so an untreated simulation understates
                # the harm. The agonist is now APPLIED, at the measured
                # activity, which cellular_module turns into a faster
                # cancer cycle because it divides the division time by
                # the AR fraction.
                note = (f"{drug_name} is an AGONIST on this patient's AR "
                        f"{agonist_on}: applied as AR activation at "
                        f"{AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY:.2f}x the "
                        f"untreated baseline, NOT as a blockade "
                        f"({AR_AGONIST_ACTIVITY_SOURCE})")
                self.last_notes.append(note)
                log.warning("ParameterBridge: %s", note)
                configs.setdefault("ar_signaling", {}).update({
                    "ar_transcriptional_activity":
                        AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY,
                })
                # The class blockade and the target mapping must still NOT
                # be applied -- they would reimpose suppression on top of
                # the activation and the two would cancel.
                continue
            # Strategy 1: Target-based mapping (highest specificity)
            for target in (entity.targets or []):
                target_upper = target.upper()
                if target_upper in DRUG_TARGET_PARAM_MAP:
                    target_params = DRUG_TARGET_PARAM_MAP[target_upper]
                    for mod, params in target_params.items():
                        configs.setdefault(mod, {}).update(params)
                    log.debug("Drug %s: target %s → %s", drug_name, target_upper, target_params)

            # Strategy 2: Drug class mapping
            if drug_class in DRUG_CLASS_PARAM_MAP:
                class_params = DRUG_CLASS_PARAM_MAP[drug_class]
                for mod, params in class_params.items():
                    configs.setdefault(mod, {}).update(params)
                log.debug("Drug %s: class=%s → %s", drug_name, drug_class, class_params)

            # Strategy 3: Infer checkpoint inhibitor from mechanism text
            elif "checkpoint" in mechanism or "pd-1" in mechanism or "pd-l1" in mechanism:
                for mod, params in DRUG_CLASS_PARAM_MAP.get("checkpoint_inhibitor", {}).items():
                    configs.setdefault(mod, {}).update(params)

        return configs

    def _map_genes_to_params(
        self, gene_ids: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Convert Gene entities to simulation parameters."""
        configs: Dict[str, Dict[str, Any]] = {}

        # Collect gene properties
        oncogene_count = 0
        suppressor_count = 0
        has_ar = False

        for gene_id in gene_ids:
            entity = self._store.get_entity(gene_id)
            if not isinstance(entity, Gene):
                continue

            symbol = (entity.symbol or entity.name or "").upper()
            gene_type = (entity.gene_type or "").lower()

            # Specific gene overrides
            if symbol in GENE_SPECIFIC_PARAM_MAP:
                for mod, params in GENE_SPECIFIC_PARAM_MAP[symbol].items():
                    configs.setdefault(mod, {}).update(params)

            if symbol == "AR":
                has_ar = True

            # Count gene types for aggregate effects
            if "oncogene" in gene_type:
                oncogene_count += 1
            elif "tumor_suppressor" in gene_type or "suppressor" in gene_type:
                suppressor_count += 1

        # Aggregate gene-type effects (scaled by count)
        if oncogene_count >= 3:
            configs.setdefault("molecular", {}).setdefault("transcription_rate", 1.5)
            configs.setdefault("cellular", {}).setdefault("division_time_cancer", 8.0)
        elif oncogene_count >= 1:
            configs.setdefault("molecular", {}).setdefault("transcription_rate", 1.2)

        if suppressor_count >= 2:
            configs.setdefault("molecular", {}).setdefault("mutation_rate", 0.005)

        # Whether castration can kill this tumour's cells (Westin 1995): a
        # tumour carrying a blocker slows but does not die of it.
        #
        # ONLY the blocked branch is set. Finding a blocker is a positive
        # result; not finding one is not, and the difference is the whole
        # reason this is one line and not two.
        #
        # This used to read `0.0 if blocked else 1.0`, and the else was
        # the most flattering value in the range: 1.0 marks EVERY cancer
        # cell ar_dependent (cellular_module.py:1230), i.e. the whole
        # tumour killable by androgen withdrawal. Nothing sources it.
        # Westin's responders raised their apoptotic index by about one
        # percentage point, not to 100%, and the paper classified 6 of 18
        # TUMOURS -- the per-cell reading is an ESTIMATE that
        # cellular_module.py:357-365 labels as one. Asserting 1.0 shed
        # that label and replaced a declared estimate with a certainty.
        #
        # Worse, the absence of a blocker is mostly the absence of a
        # MEASUREMENT. Westin read Bcl-2 and c-myc as OVER-EXPRESSION,
        # which no coding variant evidences and which PatientProfile has
        # no field for; BCL2 is not even in CANCER_DRIVER_GENES or the
        # entity library, so it can never match on any route that exists.
        # And a TRUNCATING TP53 -- 36% of TP53-mutant tumours in the SU2C
        # cohort -- is IHC-negative, so it fell through to 1.0: a
        # functionally dead p53 producing a maximally castration-sensitive
        # tumour, the exact inversion of the finding.
        #
        # So: a blocker speaks, its absence does not, and an unmeasured
        # tumour keeps the labelled population prior (a third) from
        # cellular_module.py:549.
        if gene_ids:
            blocked = any((self._store.get_entity(g).symbol or "").upper() in CASTRATION_APOPTOSIS_BLOCKERS
                          for g in gene_ids if isinstance(self._store.get_entity(g), Gene))
            if blocked:
                configs.setdefault("cellular", {})["ar_dependent_fraction"] = 0.0
        # If AR pathway genes present, default to AR signaling ODE system
        if has_ar:
            configs.setdefault("ode", {}).setdefault("system", "ar_signaling")

        return configs

    def _map_initial_conditions(
        self,
        initial_cell_counts: Dict[str, int],
        initial_field_values: Dict[str, float],
    ) -> Dict[str, Dict[str, Any]]:
        """Map scenario initial conditions to module params."""
        configs: Dict[str, Dict[str, Any]] = {}

        if initial_cell_counts:
            cellular = {}
            immune = {}
            for cell_type, count in initial_cell_counts.items():
                ct_lower = cell_type.lower().replace(" ", "_")
                if ct_lower in ("normal", "normal_cells", "epithelial"):
                    cellular["n_normal_cells"] = count
                elif ct_lower in ("cancer", "cancer_cells", "tumor"):
                    cellular["n_cancer_cells"] = count
                elif ct_lower in ("t_cell", "t_cells", "cd8_t_cell"):
                    immune["n_t_cells"] = count
                elif ct_lower in ("nk_cell", "nk_cells", "nk"):
                    immune["n_nk_cells"] = count
                elif ct_lower in ("macrophage", "macrophages"):
                    immune["n_macrophages"] = count

            if cellular:
                configs["cellular"] = cellular
            if immune:
                configs["immune"] = immune

        if initial_field_values:
            vascular = {}
            for field_name, value in initial_field_values.items():
                fn_lower = field_name.lower()
                if fn_lower in ("oxygen", "o2"):
                    vascular["arterial_O2"] = value
                elif fn_lower in ("glucose",):
                    vascular["arterial_glucose"] = value

            if vascular:
                configs["vascular"] = vascular

        return configs

    # ── Merge utility ──────────────────────────────────────────────────

    @staticmethod
    def _merge_configs(
        *config_dicts: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Merge multiple module config dicts. Later values override earlier."""
        result: Dict[str, Dict[str, Any]] = {}

        for cfg in config_dicts:
            for module, params in cfg.items():
                if module not in result:
                    result[module] = {}
                result[module].update(params)

        return result

    # ── Validation ─────────────────────────────────────────────────────

    @staticmethod
    def validate_config(
        module_configs: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        """Validate parameter names against known module schemas.

        Returns list of warning strings (empty = all valid).
        """
        warnings = []
        for module, params in module_configs.items():
            if module not in MODULE_PARAM_SCHEMA:
                continue  # Unknown modules are OK (forward compat)
            known = MODULE_PARAM_SCHEMA[module]
            for param_name in params:
                if param_name not in known:
                    # Not necessarily an error — modules accept extra params
                    # via their config dict. Log for debugging.
                    warnings.append(
                        f"Module '{module}': param '{param_name}' not in known schema"
                    )
        return warnings

    # ── Convenience ────────────────────────────────────────────────────

    def infer_enabled_modules(
        self,
        scenario: SimulationScenario,
        module_configs: Dict[str, Dict[str, Any]],
    ) -> Dict[str, bool]:
        """Infer which modules should be enabled based on scenario content."""
        enabled = {
            "cellular": True,
            "immune": True,
            "vascular": True,
            "lymphatic": True,
            "molecular": True,
            "spatial": True,
            "epigenetic": True,
            "circadian": True,
            "morphogen": True,
        }

        # Enable ODE module if ODE params present
        if "ode" in module_configs and module_configs["ode"]:
            enabled["ode"] = True

        # Enable BNGL module if BNGL params present
        if "bngl" in module_configs and module_configs["bngl"]:
            enabled["bngl"] = True

        # Enable hybrid if hybrid params present
        if "hybrid" in module_configs and module_configs["hybrid"]:
            enabled["hybrid"] = True

        # Enable smoldyn if smoldyn params present
        if "smoldyn" in module_configs and module_configs["smoldyn"]:
            enabled["smoldyn"] = True

        return enabled
