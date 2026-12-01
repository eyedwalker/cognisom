"""
Reaction Network Builder
=========================

Converts entity interaction networks into ODE systems that can be
simulated by the GPU ODE solver. This is Layer 3 of the entity-driven
simulation integration.

Given a set of biological entities with their interacts_with relationships
and physics_params, this module:

1. Identifies species (molecules/proteins that change over time)
2. Builds reaction equations from interaction types
3. Extracts rate constants from entity physics_params
4. Generates a complete ODESystem compatible with cognisom's solver

Supported reaction types:
- Binding: A + B ⇌ AB (reversible, from kd_nm)
- Activation: A activates B (Michaelis-Menten, from km/kcat)
- Inhibition: A inhibits B (competitive, from ki)
- Phosphorylation: Enzyme phosphorylates substrate (enzymatic, from kcat/km)
- Catalysis: Enzyme catalyzes substrate conversion
- Production/degradation: constitutive synthesis and turnover

Usage:
    from cognisom.genomics.reaction_builder import ReactionNetworkBuilder
    from cognisom.library.store import EntityStore

    store = EntityStore()
    builder = ReactionNetworkBuilder(store)

    # Build AR signaling from entity interactions
    system = builder.build_pathway("AR Signaling")

    # Or build from specific entities
    system = builder.build_from_entities(["AR", "DHT", "PSA", "FOXA1"])
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from cognisom.library.store import EntityStore

log = logging.getLogger(__name__)


@dataclass
class Species:
    """A molecular species in the ODE system."""
    name: str
    initial_value: float = 0.0
    entity_name: str = ""  # Source entity


@dataclass
class Reaction:
    """A biochemical reaction with rate law."""
    name: str
    reaction_type: str  # "binding", "activation", "inhibition", etc.
    reactants: List[str] = field(default_factory=list)
    products: List[str] = field(default_factory=list)
    parameters: Dict[str, float] = field(default_factory=dict)
    source_entity: str = ""
    target_entity: str = ""


@dataclass
class EntityODESystem:
    """Complete ODE system built from entity interactions.

    Compatible with cognisom's ODESystem format for the GPU solver.
    """
    n_species: int = 0
    species_names: List[str] = field(default_factory=list)
    species_initial: List[float] = field(default_factory=list)
    reactions: List[Reaction] = field(default_factory=list)
    parameters: Dict[str, float] = field(default_factory=dict)
    _species_index: Dict[str, int] = field(default_factory=dict)

    def get_rhs_func(self) -> Callable:
        """Generate the right-hand-side function for the ODE solver."""
        idx = self._species_index
        reactions = self.reactions
        params = self.parameters
        n = self.n_species

        def rhs(t: float, y: np.ndarray, p: Dict) -> np.ndarray:
            # Use passed params or stored params
            pp = p if p else params
            dydt = np.zeros_like(y)

            for rxn in reactions:
                if rxn.reaction_type == "transcription":
                    # mRNA production: d[mRNA]/dt += k_tx
                    product = rxn.products[0]
                    k = pp.get(rxn.parameters.get("rate_key", ""), 1.0)
                    if product in idx:
                        dydt[..., idx[product]] += k

                elif rxn.reaction_type == "degradation":
                    # Degradation: d[X]/dt -= k_deg * [X]
                    species = rxn.reactants[0]
                    k = pp.get(rxn.parameters.get("rate_key", ""), 0.1)
                    if species in idx:
                        dydt[..., idx[species]] -= k * y[..., idx[species]]

                elif rxn.reaction_type == "translation":
                    # Protein from mRNA: d[Protein]/dt += k_tl * [mRNA]
                    mrna = rxn.reactants[0]
                    protein = rxn.products[0]
                    k = pp.get(rxn.parameters.get("rate_key", ""), 10.0)
                    if mrna in idx and protein in idx:
                        dydt[..., idx[protein]] += k * y[..., idx[mrna]]

                elif rxn.reaction_type == "binding":
                    # A + B ⇌ AB: d[A]/dt -= k_on*[A]*[B] - k_off*[AB]
                    a, b = rxn.reactants[0], rxn.reactants[1]
                    ab = rxn.products[0]
                    k_on = pp.get(rxn.parameters.get("k_on_key", ""), 100.0)
                    k_off = pp.get(rxn.parameters.get("k_off_key", ""), 10.0)
                    if a in idx and b in idx and ab in idx:
                        binding_flux = k_on * y[..., idx[a]] * y[..., idx[b]]
                        unbinding_flux = k_off * y[..., idx[ab]]
                        dydt[..., idx[a]] -= binding_flux - unbinding_flux
                        dydt[..., idx[b]] -= binding_flux - unbinding_flux
                        dydt[..., idx[ab]] += binding_flux - unbinding_flux

                elif rxn.reaction_type == "michaelis_menten":
                    # NOTE: this is saturating activation by the regulator,
                    # d[P]/dt += Vmax*[A]/(Km+[A]) -- a Hill-1 term in the
                    # ACTIVATOR concentration. It is not Michaelis-Menten:
                    # there is no substrate in the expression and nothing is
                    # consumed, so the reaction does not conserve mass. The
                    # name is kept because it is persisted in stored
                    # networks; the comment previously claimed the MM form
                    # Vmax*[E]*[S]/(Km+[S]), which is not what runs.
                    # Reactions are built from "activates" interactions,
                    # where a saturating activation term is defensible --
                    # but callers should not read this as enzyme kinetics.
                    enzyme = rxn.reactants[0]
                    product = rxn.products[0]
                    vmax = pp.get(rxn.parameters.get("vmax_key", ""), 2.0)
                    km = pp.get(rxn.parameters.get("km_key", ""), 10.0)
                    if enzyme in idx and product in idx:
                        e_conc = y[..., idx[enzyme]]
                        dydt[..., idx[product]] += vmax * e_conc / (km + e_conc)

                elif rxn.reaction_type == "inhibition":
                    # Inhibitor reduces target: d[T]/dt -= k_inh * [I] * [T] / (Ki + [I])
                    inhibitor = rxn.reactants[0]
                    target = rxn.products[0]
                    k_inh = pp.get(rxn.parameters.get("k_inh_key", ""), 0.5)
                    ki = pp.get(rxn.parameters.get("ki_key", ""), 10.0)
                    if inhibitor in idx and target in idx:
                        i_conc = y[..., idx[inhibitor]]
                        dydt[..., idx[target]] -= k_inh * i_conc * y[..., idx[target]] / (ki + i_conc)

                elif rxn.reaction_type == "constant_input":
                    # Constant production: d[X]/dt += k_input
                    species = rxn.products[0]
                    k = pp.get(rxn.parameters.get("rate_key", ""), 1.0)
                    if species in idx:
                        dydt[..., idx[species]] += k

            return dydt

        return rhs

    def to_ode_system(self):
        """Convert to format compatible with cognisom's ODESystem."""
        from cognisom.gpu.ode_solver import ODESystem
        return ODESystem(
            n_species=self.n_species,
            species_names=self.species_names,
            rhs_func=self.get_rhs_func(),
            parameters=self.parameters,
            stiff=True,
        )


#: Half-maximal activated-receptor concentration for AR-driven
#: transcription, nM. This used to read the AR gene's
#: ``dna_binding_kd_nm`` -- 0.5 nM, an in-vitro affinity for naked DNA --
#: which put the induction term 97.6% saturated at the 13.7 nM the
#: AR-DHT complex actually settles at, so PSA moved 1.46x across a 20x
#: change in androgen.
#:
#: The quantity wanted is the receptor concentration at which androgen
#: response elements are half occupied IN A CELL, against chromatin and
#: with the pioneer factor present. Belikov, Berg & Wrange 2016 (Nucleic
#: Acids Res 44:3045, PMID 26657626) measured exactly that: apparent Kd
#: ~0.13 uM for AR at a composite androgen-responsive element carrying
#: one FoxA1 site and one palindromic hormone-receptor site "known to
#: bind one receptor homodimer", determined in vivo in Xenopus oocyte
#: nuclei by dimethylsulphate footprinting, with FoxA1 -- the prostate
#: AR pioneer factor -- strongly cooperative in the binding.
#:
#: Caveats, because this is a proxy and not a KLK3 measurement: it is a
#: heterologous in-vivo system, not prostate epithelium; it is receptor
#: occupancy rather than transcription rate, so using it as a Km assumes
#: transcription follows occupancy; and the element is a model composite
#: ARE rather than the KLK3 enhancer. It is nonetheless the right KIND
#: of quantity measured in the right KIND of context, which the 0.5 nM
#: was not.
AR_ARE_APPARENT_KD_NM = 130.0

def library_ar_system() -> "EntityODESystem":
    """The AR/PSA pathway the engine runs, built from the entity library.

    One builder for every caller -- ARSignalingModule, ODEModule -- so
    the engine has one AR pathway. ``gpu.ode_solver.ODESystem.
    ar_signaling_pathway`` is a literal-parameter stand-in kept for the
    solver's own tests; it is not the pathway and its constants (k_bind
    100, K_psa 10) are not the library's (3.6, 130). K_psa is the apparent
    ARE dissociation constant above, not the 0.5 nM AR-DNA affinity this
    docstring used to quote -- see AR_ARE_APPARENT_KD_NM for why the two
    are different quantities.
    """
    import contextlib
    import io

    from cognisom.library.store import EntityStore

    with contextlib.redirect_stdout(io.StringIO()):
        store = EntityStore()
        return ReactionNetworkBuilder(store).build_ar_signaling()


class ReactionNetworkBuilder:
    """Build ODE systems from entity library interactions.

    Example:
        builder = ReactionNetworkBuilder(EntityStore())

        # Build AR signaling pathway from entities
        system = builder.build_ar_signaling()

        # Or build custom system from named entities
        system = builder.build_from_entity_names(["AR", "DHT", "PSA"])
    """

    def __init__(self, store: EntityStore):
        self.store = store

    def build_ar_signaling(self) -> EntityODESystem:
        """Build AR signaling pathway ODE system from entity library.

        Replaces the hardcoded ar_signaling_pathway() in ode_solver.py
        with entity-driven parameters.

        Species: AR_mRNA, AR, DHT, AR_DHT, PSA_mRNA, PSA
        """
        system = EntityODESystem()

        # Get entity parameters
        ar = self.store.find_entity_by_name("AR", "gene")
        ar_pp = (ar.physics_params if ar and hasattr(ar, "physics_params") else {}) or {}

        # Species
        species_list = [
            Species("AR_mRNA", 0.0, "AR"),
            Species("AR", 0.0, "AR"),
            Species("DHT", 1.0, "DHT"),
            Species("AR_DHT", 0.0, "AR"),
            Species("PSA_mRNA", 0.0, "PSA"),
            Species("PSA", 0.0, "PSA"),
        ]

        system.n_species = len(species_list)
        system.species_names = [s.name for s in species_list]
        system.species_initial = [s.initial_value for s in species_list]
        system._species_index = {s.name: i for i, s in enumerate(species_list)}

        # Parameters. Every rate that is not read from the entity
        # library comes from ar_pathway_parameters, which says what
        # each one rests on and what it implies -- no inline literals.
        from cognisom.genomics import ar_pathway_parameters as arp
        system.parameters = {
            # AR transcription/translation/degradation
            "k_ar_tx": ar_pp.get("transcription_rate_mrna_per_hour",
                                 arp.K_AR_TRANSCRIPTION_FALLBACK.value),
            # Via the resolver, not ar_pp["half_life_hours"] directly: the
            # library writes half-lives under several unit-suffixed names
            # and this read saw only one of them. The previous expression
            # was also `0.693/x if x else 0.5`, so its own 3.0 default was
            # unreachable -- an entity with no half-life took 0.5 and the
            # stated fallback never applied.
            "k_ar_m_deg": (degradation_rate_per_hour(ar_pp)
                           if degradation_rate_per_hour(ar_pp) is not None
                           else arp.K_AR_MRNA_DEGRADATION_FALLBACK.value),
            "k_ar_tl": arp.K_AR_TRANSLATION.value,
            "k_ar_deg": arp.K_AR_DEGRADATION.value,

            # AR-DHT binding — from entity interacts_with
            "k_bind": _get_binding_rate(ar, "DHT", default_on=100.0),
            "k_unbind": _get_unbinding_rate(ar, "DHT", default_off=10.0),

            # DHT dynamics
            "DHT_input": arp.DHT_INPUT.value,
            "k_dht_deg": arp.K_DHT_DEGRADATION.value,
            "k_complex_deg": arp.K_COMPLEX_DEGRADATION.value,

            # PSA dynamics
            "k_psa_tx": arp.K_PSA_TRANSCRIPTION.value,
            "K_psa": AR_ARE_APPARENT_KD_NM,
            "k_psa_m_deg": arp.K_PSA_MRNA_DEGRADATION.value,
            "k_psa_tl": arp.K_PSA_TRANSLATION.value,
            "k_psa_deg": arp.K_PSA_DEGRADATION.value,
        }

        # Reactions
        system.reactions = [
            Reaction("AR_transcription", "transcription", [], ["AR_mRNA"],
                     {"rate_key": "k_ar_tx"}, source_entity="AR"),
            Reaction("AR_mRNA_degradation", "degradation", ["AR_mRNA"], [],
                     {"rate_key": "k_ar_m_deg"}, source_entity="AR"),
            Reaction("AR_translation", "translation", ["AR_mRNA"], ["AR"],
                     {"rate_key": "k_ar_tl"}, source_entity="AR"),
            Reaction("AR_degradation", "degradation", ["AR"], [],
                     {"rate_key": "k_ar_deg"}, source_entity="AR"),
            Reaction("AR_DHT_binding", "binding", ["AR", "DHT"], ["AR_DHT"],
                     {"k_on_key": "k_bind", "k_off_key": "k_unbind"},
                     source_entity="AR", target_entity="DHT"),
            Reaction("DHT_input", "constant_input", [], ["DHT"],
                     {"rate_key": "DHT_input"}, source_entity="DHT"),
            Reaction("DHT_degradation", "degradation", ["DHT"], [],
                     {"rate_key": "k_dht_deg"}, source_entity="DHT"),
            Reaction("AR_DHT_degradation", "degradation", ["AR_DHT"], [],
                     {"rate_key": "k_complex_deg"}, source_entity="AR"),
            Reaction("PSA_transcription", "michaelis_menten", ["AR_DHT"], ["PSA_mRNA"],
                     {"vmax_key": "k_psa_tx", "km_key": "K_psa"},
                     source_entity="AR_DHT", target_entity="PSA"),
            Reaction("PSA_mRNA_degradation", "degradation", ["PSA_mRNA"], [],
                     {"rate_key": "k_psa_m_deg"}, source_entity="PSA"),
            Reaction("PSA_translation", "translation", ["PSA_mRNA"], ["PSA"],
                     {"rate_key": "k_psa_tl"}, source_entity="PSA"),
            Reaction("PSA_degradation", "degradation", ["PSA"], [],
                     {"rate_key": "k_psa_deg"}, source_entity="PSA"),
        ]

        # Reported from the parameters the system will actually integrate.
        # Re-reading ar_pp here with its own defaults logged numbers the run
        # was not using, and logged 0.0 for an absent value while the system
        # quietly used a fallback.
        k_on = system.parameters["k_bind"]
        log.info(
            "Built AR signaling ODE: %d species, %d reactions, %d parameters "
            "(AR-DHT Kd=%.3g nM, PSA induction Km=%.3g nM, "
            "AR mRNA k_deg=%.3g /h)",
            system.n_species, len(system.reactions), len(system.parameters),
            (system.parameters["k_unbind"] / k_on) if k_on else float("nan"),
            system.parameters["K_psa"], system.parameters["k_ar_m_deg"],
        )
        return system

    def build_from_entity_names(self, entity_names: List[str]) -> EntityODESystem:
        """Build a custom ODE system from named entities and their interactions.

        Automatically discovers species, reactions, and parameters from
        entity physics_params and interacts_with fields.
        """
        system = EntityODESystem()
        entities = []
        for name in entity_names:
            e = self.store.find_entity_by_name(name, None)
            if e:
                entities.append(e)

        if not entities:
            log.warning("No entities found for: %s", entity_names)
            return system

        # Collect species (each entity = one species)
        species_map = {}
        for i, e in enumerate(entities):
            species_map[e.name] = i
            pp = e.physics_params if hasattr(e, "physics_params") else {}
            system.species_names.append(e.name)
            system.species_initial.append(pp.get("initial_concentration", 0.0))

        system.n_species = len(species_map)
        system._species_index = species_map

        # Build reactions from interacts_with
        rxn_count = 0
        for e in entities:
            pp = e.physics_params if hasattr(e, "physics_params") else {}
            interactions = e.interacts_with if hasattr(e, "interacts_with") else []

            # Add degradation for this species
            k_deg = degradation_rate_per_hour(pp)
            if k_deg:
                deg_key = f"k_deg_{e.name}"
                system.parameters[deg_key] = k_deg
                system.reactions.append(Reaction(
                    f"{e.name}_degradation", "degradation", [e.name], [],
                    {"rate_key": deg_key}, source_entity=e.name))
                rxn_count += 1

            # Add reactions from interactions
            for inter in (interactions or []):
                target = inter.get("target", "")
                itype = inter.get("type", "")
                kd = resolve_kd_nm(inter)

                if target not in species_map:
                    continue  # Target not in our system

                if itype == "binds_to" and kd:
                    # Reversible binding
                    complex_name = f"{e.name}_{target}"
                    if complex_name not in species_map:
                        species_map[complex_name] = len(system.species_names)
                        system.species_names.append(complex_name)
                        system.species_initial.append(0.0)
                        system.n_species += 1

                    k_on_key = f"k_on_{e.name}_{target}"
                    k_off_key = f"k_off_{e.name}_{target}"
                    # Derived as a pair so k_off/k_on reproduces the
                    # declared Kd exactly (see rates_from_kd).
                    k_on, k_off = rates_from_kd(kd)
                    system.parameters[k_on_key] = k_on
                    system.parameters[k_off_key] = k_off

                    system.reactions.append(Reaction(
                        f"{e.name}_{target}_binding", "binding",
                        [e.name, target], [complex_name],
                        {"k_on_key": k_on_key, "k_off_key": k_off_key},
                        source_entity=e.name, target_entity=target))
                    rxn_count += 1

                elif itype == "activates":
                    vmax_key = f"vmax_{e.name}_to_{target}"
                    km_key = f"km_{e.name}_to_{target}"
                    system.parameters[vmax_key] = _vmax_per_s(e, target)
                    system.parameters[km_key] = _km_um(e, target, kd)

                    system.reactions.append(Reaction(
                        f"{e.name}_activates_{target}", "michaelis_menten",
                        [e.name], [target],
                        {"vmax_key": vmax_key, "km_key": km_key},
                        source_entity=e.name, target_entity=target))
                    rxn_count += 1

                elif itype == "inhibits":
                    k_inh_key = f"k_inh_{e.name}_on_{target}"
                    ki_key = f"ki_{e.name}_on_{target}"
                    system.parameters[k_inh_key] = 0.5
                    system.parameters[ki_key] = kd if kd else 10.0

                    system.reactions.append(Reaction(
                        f"{e.name}_inhibits_{target}", "inhibition",
                        [e.name], [target],
                        {"k_inh_key": k_inh_key, "ki_key": ki_key},
                        source_entity=e.name, target_entity=target))
                    rxn_count += 1

        system._species_index = species_map
        log.info(
            "Built custom ODE: %d species, %d reactions from %d entities",
            system.n_species, rxn_count, len(entities))
        return system


# ── Units and thermodynamic consistency ─────────────────────────────
#
# The entity library encodes units in key names (`kd_nm`, `kd_um`,
# `half_life_hours`, `half_life_min`) with no parser, so every read site
# has to do the conversion itself or silently import the wrong magnitude.
# These helpers are that parser, in one place.
#
# The system's concentrations are nanomolar and its rates are per hour;
# everything below returns those units.

# Typical protein-protein association rate, 1e6 M^-1 s^-1, expressed in
# nM^-1 h^-1:  1e6 * 3600 / 1e9 = 3.6. Association rates for folded
# proteins cluster in the 1e5-1e7 M^-1 s^-1 band (Schreiber, Haran & Zhou,
# "Fundamental aspects of protein-protein association kinetics", Chem Rev
# 109:839-860, 2009), and this is the middle of it. It is used as the
# reference k_on so that k_off can be *derived* rather than guessed.
DEFAULT_K_ON_PER_NM_PER_HOUR = 3.6

#: Fallbacks used when an entity records no kinetics. They are uniform
#: across every enzyme that reaches them, so they cannot be right for more
#: than one, and reaching one is logged. ATM's stored kinase_kcat_per_s is
#: 2.0 -- exactly this value -- which is the clearest sign in the library
#: that a fallback has been copied back into the data as if measured.
DEFAULT_VMAX_PER_S = 2.0
DEFAULT_KM_UM = 10.0


def resolve_kd_nm(interaction: Dict) -> Optional[float]:
    """Read a dissociation constant out of an interaction, in nM.

    Handles the unit-suffixed key variants the seed catalogs actually
    use. The previous expression --
    ``inter.get("kd_nm", inter.get("kd_um", 0))`` -- returned a
    micromolar number unconverted whenever only ``kd_um`` was present,
    understating Kd by 1000x. ``seed_checkpoints`` uses ``kd_um`` and
    ``seed_data`` uses ``kd_nm``, so both paths are live.
    """
    if not interaction:
        return None
    for key, to_nm in (
        ("kd_pm", 1e-3),
        ("kd_nm", 1.0),
        ("kd_um", 1e3),
        ("kd_mm", 1e6),
        ("kd_m", 1e9),
    ):
        value = interaction.get(key)
        if value:
            try:
                kd = float(value) * to_nm
            except (TypeError, ValueError):
                continue
            if kd > 0:
                return kd
    return None


def resolve_half_life_hours(physics_params: Dict) -> Optional[float]:
    """Read a half-life out of physics_params, in hours.

    The previous test was ``if "min" in str(pp.get("half_life_min", ""))``,
    which asks whether the substring "min" appears inside the *number*
    (``str(30.0)`` is ``"30.0"``). It is never true, so every entity
    carrying ``half_life_min`` had its minutes read as hours -- a 60x
    understatement of every degradation rate derived from one.
    """
    if not physics_params:
        return None
    for key, to_hours in (
        # The typed names first. A gene row's half-life is its
        # TRANSCRIPT's -- this function's one production caller turns it
        # into k_ar_m_deg, an mRNA degradation rate -- so mrna_ leads.
        ("mrna_half_life_hours", 1.0),
        ("protein_turnover_half_life_hours", 1.0),
        ("circulating_half_life_hours", 1.0),
        ("elimination_half_life_hours", 1.0),
        ("half_life_hours", 1.0),
        ("half_life_h", 1.0),
        ("half_life_min", 1.0 / 60.0),
        ("half_life_minutes", 1.0 / 60.0),
        ("half_life_sec", 1.0 / 3600.0),
        ("half_life_seconds", 1.0 / 3600.0),
        ("half_life_days", 24.0),
    ):
        value = physics_params.get(key)
        if value:
            try:
                hours = float(value) * to_hours
            except (TypeError, ValueError):
                continue
            if hours > 0:
                return hours
    return None


def degradation_rate_per_hour(physics_params: Dict) -> Optional[float]:
    """First-order degradation constant, ln(2)/t_half, in per-hour."""
    half_life = resolve_half_life_hours(physics_params)
    if half_life is None:
        return None
    return 0.6931471805599453 / half_life


def _same_substrate(substrate: str, target: str) -> bool:
    """Whether a catalytic constant's substrate is this reaction's target.

    Measured on the current library, none of the nine entities holding both
    a Michaelis constant and an ``activates`` edge matches: CD73's Km is for
    AMP while it activates A2AR, IDO1's is for tryptophan while it activates
    AhR and GCN2, WEE1's is for CDK1 while it activates TP53. That is not an
    accident of naming -- an ``activates`` edge here is a signalling
    relationship, and the target is a downstream receptor or kinase rather
    than the chemical the enzyme turns over. IDO1 activates AhR through
    kynurenine; AhR is not its substrate.

    So a stored catalytic Km is almost never the half-saturation constant
    these reactions need, and using it because the names both say "km" is
    the error this check exists to prevent. Without it, aliasing eleven
    substrate-specific key names onto one ``km_um`` turns a lost label into
    a wrong number.
    """
    if not substrate or not target:
        return False
    a, b = substrate.strip().lower(), target.strip().lower()
    return a == b or a in b or b in a


def _vmax_per_s(entity, target: str) -> float:
    """Turnover number for an activation, in per-second.

    Reads through :func:`get_parameter` so the alias table is honoured.
    The previous expression was ``pp.get("kinase_kcat_per_s", 2.0)``, a
    literal-key read: the library writes kcat under six names and in two
    time units, so every entity storing it as ``kcat_per_s``,
    ``catalytic_kcat_per_s``, ``protease_kcat_per_s`` or either
    ``_per_min`` variant silently fell to 2.0 while the library displayed
    something else. Measured on the current library, nine of the thirteen
    entities with an ``activates`` edge diverged that way, EZH2 worst at a
    stored 0.025 /s against a used 2.0 -- 240x, in the direction that makes
    a slow methyltransferase as fast as everything else.

    A missing value is logged rather than quietly defaulted. The fallback
    is uniform across every enzyme that hits it, so it cannot be right for
    more than one of them, and a silent uniform rate is the failure this
    whole module keeps rediscovering.
    """
    from cognisom.library.parameters import get_parameter

    pv = get_parameter(entity, "kcat_per_s")
    if pv is not None and pv.value > 0:
        return float(pv.value)
    log.warning(
        "no turnover number for %s activating %s; using the uniform "
        "fallback %.3g /s, which is not a measurement of this enzyme",
        getattr(entity, "name", "?"), target, DEFAULT_VMAX_PER_S,
    )
    return DEFAULT_VMAX_PER_S


def _km_um(entity, target: str, kd_nm: Optional[float]) -> float:
    """Half-saturation constant for an activation, in micromolar.

    Prefers the entity's own Michaelis constant. The previous expression
    was ``kd if kd else 10.0``, which never consulted any ``km_*`` field,
    so all eleven Michaelis constants in the library were unread, and
    substituted a dissociation constant for a Michaelis constant.

    Those are different quantities: Kd is k_off/k_on at binding
    equilibrium, Km is (k_off + k_cat)/k_on, so they agree only when
    turnover is slow against unbinding. Falling back to a Kd is defensible
    as an approximation and is kept, but it is now said out loud instead of
    being indistinguishable from a measured Km. Note the unit change --
    Kd is carried in nM and this returns uM.
    """
    from cognisom.library.parameters import get_parameter, km_substrate

    pv = get_parameter(entity, "km_um")
    if pv is not None and pv.value > 0:
        substrate = km_substrate(entity)
        if _same_substrate(substrate, target):
            return float(pv.value)
        log.warning(
            "%s records a Michaelis constant of %.4g uM measured against "
            "%s, which is not %s; not using it for this reaction",
            getattr(entity, "name", "?"), pv.value,
            substrate or "an unrecorded substrate", target,
        )
    if kd_nm:
        log.warning(
            "no Michaelis constant for %s activating %s; approximating it "
            "with the dissociation constant %.4g nM = %.4g uM. Km is "
            "(k_off + k_cat)/k_on and Kd is k_off/k_on, so this holds only "
            "while turnover is slow against unbinding",
            getattr(entity, "name", "?"), target, kd_nm, kd_nm / 1e3,
        )
        return float(kd_nm) / 1e3
    log.warning(
        "no Michaelis constant and no dissociation constant for %s "
        "activating %s; using the uniform fallback %.3g uM",
        getattr(entity, "name", "?"), target, DEFAULT_KM_UM,
    )
    return DEFAULT_KM_UM


def rates_from_kd(kd_nm: float,
                  k_on: float = DEFAULT_K_ON_PER_NM_PER_HOUR
                  ) -> Tuple[float, float]:
    """Split a Kd into an (on, off) pair that reproduces it exactly.

    Kd is defined as k_off / k_on, so only one of the two is free once Kd
    is fixed. Choosing both independently -- as the previous code did,
    with ``k_on = 10/Kd`` and ``k_off = Kd`` -- makes the effective
    dissociation constant ``k_off/k_on = Kd^2/10``. That is not the Kd the
    entity declares, the error grows quadratically with Kd, and it breaks
    detailed balance, so the network relaxes to the wrong equilibrium. At
    the AR-DHT Kd of 0.1 nM it understates binding strength 1000-fold; at
    the AR-FOXA1 Kd of 50 nM it overstates it 5-fold in the other
    direction.

    Fixing k_on at a physically typical association rate and deriving
    k_off = k_on * Kd keeps equilibrium correct by construction, and
    leaves only the kinetic timescale approximate.
    """
    return k_on, k_on * kd_nm


def _find_interaction(entity, target_name: str,
                      require_binding: bool = False) -> Optional[Dict]:
    if not entity or not hasattr(entity, "interacts_with"):
        return None
    for inter in (entity.interacts_with or []):
        if inter.get("target", "") != target_name:
            continue
        if require_binding and inter.get("type") != "binds_to":
            continue
        return inter
    return None


def _get_binding_rate(entity, target_name: str, default_on: float = 100.0) -> float:
    """Association rate for entity->target, in nM^-1 h^-1."""
    inter = _find_interaction(entity, target_name, require_binding=True)
    kd = resolve_kd_nm(inter) if inter else None
    if kd is None:
        return default_on
    return rates_from_kd(kd)[0]


def _get_unbinding_rate(entity, target_name: str, default_off: float = 10.0) -> float:
    """Dissociation rate for entity->target, in h^-1.

    Derived from the same Kd and the same reference k_on as
    :func:`_get_binding_rate`, so the pair is thermodynamically
    consistent.
    """
    inter = _find_interaction(entity, target_name)
    kd = resolve_kd_nm(inter) if inter else None
    if kd is None:
        return default_off
    return rates_from_kd(kd)[1]
