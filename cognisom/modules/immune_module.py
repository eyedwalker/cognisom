#!/usr/bin/env python3
"""
Immune Module
=============

Handles immune system: T cells, NK cells, macrophages.

Features:
- T cells (CD8+ cytotoxic) - closed-loop TCR-pMHC recognition
- NK cells (natural killer) - activating/inhibitory receptor balance:
  KIR-HLA licensing plus missing self, resolved from the patient's
  measured class-I typing when one is on record
  (engine/py/immune/nk_receptor.py)
- Macrophages - phagocytosis, gated by the PD-1 "don't eat me" signal
  (engine/py/immune/macrophage_phagocytosis.py)
- Immune surveillance and patrol
- Cancer recognition and killing
- Chemotaxis (follow gradients)

NOT modelled here: M1/M2 macrophage polarization. The feature list used
to claim it. It exists in this platform only as a transcriptomic marker
score over *input* expression data (genomics/cell_state_classifier.py);
ImmuneCell has no polarization field, nothing in the simulation reads
one, and no measured M1/M2 ratio exists for any patient -- the only
runtime path into that classifier ends at a synthetic expression
generator that plants the M2 markers it then rediscovers. Simulating
polarization is worth doing; seeding it from that number is not.
"""

import logging
import sys
sys.path.insert(0, '..')

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field

from cognisom.core.module_base import SimulationModule
from cognisom.core.event_bus import EventTypes
from cognisom.engine.py.immune.mhc_loading import (
    MHCPresentation,
    occupancy_from_ic50,
)
from cognisom.engine.py.immune.tcr_repertoire import (
    EXHAUSTION_ONSET_HOURS,
    SPECIFICITY_COGNATE,
    SPECIFICITY_HASH,
    ExhaustionState,
    TCRMatch,
    TCRRepertoire,
)
from cognisom.engine.py.immune.tcell_kill import kill_outcome
from cognisom.engine.py.immune.tme_classifier import (
    TMEClassification,
    classify_tme as _classify_tme,
)
from cognisom.engine.py.spatial.ecm_barrier import (
    detection_attenuation,
    motility_attenuation,
)
from cognisom.engine.py.immune.sympathetic import (
    DEFAULT_MAX_SUPPRESSION,
    SympatheticState,
    sympathetic_attenuation,
    sympathetic_state,
)
from cognisom.engine.py.immune.nk_receptor import (
    DEFAULT_ACTIVATION_THRESHOLD,
    DEFAULT_MISSING_SELF_THRESHOLD,
    UNLICENSED_RESPONSIVENESS,
    NKLicensingProfile,
    UnknownAlleleError,
    genotyped_kir,
    hla_ligand_profile,
    licensing_profile,
    draw_kir_subset,
    missing_self_recognized,
    nk_clone_decision,
    nk_decision,
    untyped_missing_self_decision,
)
from cognisom.engine.py.immune.macrophage_phagocytosis import (
    DEFAULT_PD1_MAX_SUPPRESSION,
    phagocytic_licence,
    phagocytosis_probability,
)
from cognisom.engine.py.immune.macrophage_polarization import (
    DEFAULT_ARGINASE_MAX_SUPPRESSION,
    DEFAULT_CYTOKINE_RADIUS_UM,
    DEFAULT_CYTOKINE_SATURATION_COUNT,
    DEFAULT_KILL_SPAN,
    DEFAULT_TAU_HOURS,
    NORMOXIC_OXYGEN,
    arginase_attenuation,
    arginase_attenuation,
    cytokine_output,
    hypoxia_signal,
    initial_polarization,
    kill_factor as macrophage_kill_factor,
    local_signal,
    polarization_label,
    polarization_step,
    polarization_target,
)
from cognisom.engine.py.immune.lactate import (  # noqa: E402
    DEFAULT_LACTATE_MAX_SUPPRESSION, lactate_attenuation,
)
from cognisom.engine.py.immune.kill_calibration import (  # noqa: E402
    HITS_PER_CONTACT, LETHAL_DAMAGE, MACROPHAGE_KILL_PER_CONTACT,
    MACROPHAGE_UNPROMPTED_FRACTION,
    NK_GRADED_CEILING, NK_KILL_PER_CONTACT, NK_RECOVERY_HOURS,
    NK_SERIAL_KILLS_MEAN, calibration_report, contact_hits, damage_now,
    draw_serial_kill_capacity,
)
from cognisom.engine.py.immune.treg_suppression import (  # noqa: E402
    TREG_MAX_CYTOLYTIC_LOSS, TREG_RATIO_FULL_SUPPRESSION,
    calibration_report as treg_calibration_report,
    treg_cytolytic_attenuation,
)
from cognisom.engine.py.immune.tcell_expansion import (  # noqa: E402
    DIVISION_HOURS, PROGRAM_DIVISIONS, divisions_due, expansion_report,
)

#: patrol_speed is quoted in um/min; the engine steps in hours.
MINUTES_PER_HOUR = 60.0

#: Module lineage -> the entity-library row its parameters are read from.
#: The store matches names exactly and case-sensitively, so 'NK_cell'
#: finds nothing without this table. The macrophage maps to the
#: unpolarized cell_type row because a simulated macrophage is seeded at
#: polarization 0.0 (M0); 'Macrophage M1' and 'Macrophage M2' are
#: polarized states. A lineage not listed here -- a 'Neutrophil' added by
#: hand -- is looked up under its own name as an immune_cell.
LINEAGE_ENTITY = {
    'T_cell': ('CD8+ Effector T cell', 'immune_cell'),
    'NK_cell': ('NK cell', 'immune_cell'),
    'macrophage': ('Macrophage', 'cell_type'),
}


#: Contact durations in minutes, for a lineage the library has no
#: simulation-grade value for. ILLUSTRATIVE: chosen, not measured. The
#: library supplies both T-cell contacts (75 and 8.5 min) and both NK
#: contacts (19 and 29 min); the MACROPHAGE falls back to these, and that
#: is a gap in the literature rather than an unsearched one. A macrophage
#: does not kill a tumour cell by one timed engulfment: it nibbles, and
#: whole-cell clearance takes hours of repeated trogocytosis (~25% of
#: targets phagocytosed in 3 h at an effector:target ratio of 10:1,
#: PMID:27226489; macrophage clusters need ~24 h on a tumouroid,
#: PMID:37095318). The engulfment times that ARE measured per event are
#: for beads and red cells (under 20 min, PMID:39453740), not tumour
#: cells. So no contact-to-death time comparable to the CTL and NK ones
#: was found, and none is invented here. See ImmuneModule._engage.
DEFAULT_LETHAL_CONTACT_MIN = 60.0
DEFAULT_NONLETHAL_CONTACT_MIN = 15.0
CONTACT_FIELDS = ('lethal_contact_minutes', 'nonlethal_contact_minutes')


def chase_displacement(direction: np.ndarray, distance: float,
                       speed_um_per_min: float,
                       dt_hours: float) -> np.ndarray:
    """One chase step toward a target ``distance`` um away along ``direction``.

    ``direction`` is a unit vector. Speed is um/min and the engine steps in
    hours, so the step is speed x 60 x dt -- the conversion _patrol uses.
    Both chase sites (here and the GPU-patched update in gpu/orchestrator)
    multiplied by 0.01 instead, which is 6,000x too slow: at the default
    10 um/min and dt = 0.01 h a chasing cell moved 0.001 um per step instead
    of 6 um. A cell that recognised a target from outside the 5 um kill
    radius therefore sat frozen short of it for the rest of the run, and
    only targets first seen from inside the kill radius could ever die.

    The step is capped at the remaining distance. Once it is real a cell
    must close on its target, not fly past it -- at dt = 0.05 h the uncapped
    step is 30 um, and the cell would oscillate across its target, inside
    the kill radius only by chance.
    """
    step = speed_um_per_min * MINUTES_PER_HOUR * dt_hours
    return direction * min(step, distance)


logger = logging.getLogger(__name__)


def _mhc1_surface_of(cell: Any) -> float:
    """MHC-I an arriving killer would find on ``cell``.

    ``mhc1_surface`` is the clonal level times the hypoxic factor (see
    CellState); the fallback keeps the duck-typed target objects the
    tests build working, and with ``mhc1_hypoxia`` off the two are equal
    so every path through here is unchanged by default.
    """
    surface = getattr(cell, 'mhc1_surface', None)
    if surface is None:
        surface = getattr(cell, 'mhc1_expression', 1.0)
    return float(surface)


@dataclass
class ImmuneCell:
    """State of an immune cell"""
    cell_id: int
    position: np.ndarray
    cell_type: str  # 'T_cell', 'NK_cell', 'macrophage'
    #: Lytic granules this cell is loaded with, read from the library at
    #: creation. None means the library has no sourced count for the
    #: lineage, which is the answer for a macrophage and a helper T cell
    #: and is NOT the same as zero -- zero would say the cell has
    #: degranulated, and a reserve that reaches zero would contradict the
    #: measurement that a killing cell sheds a few and stays loaded.
    lytic_granules: Optional[float] = None
    velocity: np.ndarray = None
    
    # State
    activated: bool = False
    target_cell_id: int = None
    in_blood: bool = False

    # TCR-pMHC match that activated this T cell (None for NK/macrophage
    # or for not-yet-activated T cells). Carried so _kill_target can
    # parametrize kill probability with the actual affinity that drove
    # recognition.
    active_tcr_match: Optional[TCRMatch] = None

    # Inhibitory-KIR identity of this clone, as a receptor name
    # ("KIR2DL1", ...). Drawn once at creation from the patient's NK
    # compartment and fixed for life, which is how a real NK clone's
    # receptor repertoire works. None for T cells, macrophages, and any
    # NK cell created with no patient class-I typing on record.
    kir_subset: Optional[str] = None

    # M1/M2 polarization axis, for macrophages, in [-1, +1] with
    # -1 = M1 and +1 = M2 -- the same sign convention as
    # genomics/cell2sentence._score_polarization_markers ("score:
    # -1 = pure M1, +1 = pure M2"), so a simulated macrophage and a
    # classified one are described on the same scale. 0.0 (M0,
    # unpolarized) for every other lineage and for a macrophage whose
    # polarization has not been seeded; at 0.0 the polarization-
    # dependent kill factor is exactly 1.0, so an unseeded macrophage
    # behaves exactly as it did before this field existed. See
    # engine/py/immune/macrophage_polarization.py.
    polarization: float = 0.0

    # Parameters
    speed: float = 10.0  # μm/min
    detection_radius: float = 10.0  # μm
    kill_radius: float = 5.0  # μm

    # The contact in progress, if any: when it resolves (module clock,
    # hours) and whether it ends in the target's death. Both are decided
    # once, when the contact begins; see ImmuneModule._engage.
    contact_ends_at: Optional[float] = None
    contact_lethal: bool = False

    # Serial killing, NK cells only. An NK cell kills a few targets and is
    # then spent until it recovers; see kill_calibration.NK_SERIAL_KILLS_MEAN.
    #: Targets this cell will kill before it is spent. None = unlimited
    #: (every other lineage, and NK cells with the limit turned off).
    serial_kill_capacity: Optional[int] = None
    #: Kills made since it was last fresh.
    serial_kills: int = 0
    #: Module clock (hours) at which a spent cell can kill again, or None.
    spent_until: Optional[float] = None

    #: Whether this T cell's receptor recognises the tumour at all. False
    #: is a bystander: present, moving, and blind to every cancer cell.
    #: True for every cell unless tcell_tumour_reactive_fraction is set.
    tumour_reactive: bool = True

    # Clonal expansion (T cells). `first_engaged_h` is when this cell
    # FIRST recognised its antigen, which is the only trigger the
    # program has: Kaech & Ahmed 2001 and van Stipdonk 2001 both measured
    # that division continues without further antigen, so this is set
    # once and never cleared by losing a target. `divisions_done` is
    # inherited by daughters, because the program belongs to the clone
    # rather than to the cell. See engine/py/immune/tcell_expansion.py.
    first_engaged_h: Optional[float] = None
    divisions_done: int = 0

    def __post_init__(self):
        if self.velocity is None:
            self.velocity = np.zeros(3)



#: Below this many targets a KD-tree costs more to build than the scan it
#: replaces, so the index falls back to the plain loop. Both paths return
#: the same candidates in the same order, so the threshold changes speed
#: and nothing else -- which the equivalence test pins at sizes either
#: side of it.
_INDEX_MIN_TARGETS = 32


class _CellIndex:
    """Radius queries over the cellular module's cells, in dict order.

    Built once per immune step and shared by every scan that asks "what
    is near this position". It is strictly a CANDIDATE FILTER: it
    returns a superset of ids in the cells dict's own insertion order,
    and each caller applies its own exact predicate unchanged. Nothing
    about who wins a comparison moves into this class.

    That matters because the callers disagree about their comparisons,
    and both are observable:

    * the detection pass takes the first RECOGNISED target strictly
      inside its radius, and recognition consumes the shared RNG stream
      and raises the target's PD-L1 -- so a different candidate order
      moves every pinned number in the suite;
    * ``_local_hypoxia`` keeps the nearest cell using ``<=``, so among
      equidistant cells the LAST in dict order wins. ``cKDTree.query``
      breaks ties its own way.

    The tree is also allowed to be stale about liveness: cells are
    marked dead rather than removed, and a kill pops its entry from the
    caller's own dict. Callers filter; the index never does.
    """

    __slots__ = ('_ids', '_pos', '_tree')

    def __init__(self, cells: Dict[int, Any]):
        self._ids = list(cells.keys())                 # insertion order
        self._tree = None
        self._pos = None
        if len(self._ids) >= _INDEX_MIN_TARGETS:
            try:
                from scipy.spatial import cKDTree
                self._pos = np.array(
                    [cells[cid].position for cid in self._ids], dtype=float)
                self._tree = cKDTree(self._pos)
            except Exception:
                # scipy missing or a degenerate point set: fall back to
                # the full scan rather than fail the step.
                self._tree = None

    def extent(self):
        """``(lo, hi)`` over every indexed cell, or None without a tree."""
        if self._pos is None or len(self._pos) == 0:
            return None
        return self._pos.min(axis=0), self._pos.max(axis=0)

    def candidates_within(self, position, radius: float):
        """Ids plausibly within ``radius``, in dict insertion order.

        A superset: scipy's bound is inclusive and the caller's may not
        be. Falls back to every id when there is no tree, which is the
        unindexed scan and gives the same answer more slowly.
        """
        if self._tree is None or radius <= 0.0:
            return self._ids
        hits = self._tree.query_ball_point(position, radius)
        return [self._ids[i] for i in sorted(hits)]


def _or_default(value, default):
    """`value` unless it is None. dict.get's default does not cover a stored None."""
    return default if value is None else value


class ImmuneModule(SimulationModule):
    """
    Immune system simulation module
    
    Manages:
    - T cells (CD8+ cytotoxic)
    - NK cells (natural killer)
    - Macrophages
    - Immune surveillance
    - Cancer killing
    
    Events Emitted:
    - IMMUNE_ACTIVATED: When immune cell activates
    - CANCER_KILLED: When cancer cell is killed
    - IMMUNE_RECRUITED: When new immune cell arrives
    
    Events Subscribed:
    - CELL_TRANSFORMED: Respond to new cancer
    - CELL_DIVIDED: Track cell population
    - EXOSOME_RELEASED: Detect danger signals
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)

        # Immune cell population
        self.immune_cells: Dict[int, ImmuneCell] = {}
        self.next_immune_id = 0

        # Parameters
        #
        # These three may arrive as an explicit None, not merely absent:
        # twin_config._scale_count returns None when the immune fraction was
        # never measured, deliberately, so that an unmeasured tumour is
        # distinguishable from a minimally infiltrated one. dict.get returns
        # that stored None rather than the default, so `range(self.n_t_cells)`
        # raised TypeError on every twin built by to_simulation_params from an
        # unmeasured profile -- which is every production path. The seeding
        # count falls back to the default; the fact that it was unmeasured is
        # carried separately by self.immune_profile_measured, so nothing is
        # lost by seeding a plausible population here.
        self.n_t_cells = _or_default(self.config.get('n_t_cells'), 15)
        self.n_nk_cells = _or_default(self.config.get('n_nk_cells'), 10)
        self.n_macrophages = _or_default(self.config.get('n_macrophages'), 8)
        self.patrol_speed = self.config.get('patrol_speed', 5.0)  # μm/min
        # Chemotaxis: the patrol's random direction is mixed with the
        # unit gradient of a spatial field, weight `chemotaxis_bias`
        # (0 = pure random walk, 1 = straight up the gradient). The SPEED
        # is untouched -- it stays the sourced patrol speed -- so this
        # adds no invented velocity; it only aims the one we have. The
        # field is the secreted chemokine MorphogenModule supplies.
        # 0.5 is an ESTIMATE of the chemotactic index; it is not a
        # measured number and the module reports how often it acted.
        self.chemotaxis_field = str(self.config.get('chemotaxis_field', 'cytokine'))
        self.chemotaxis_bias = float(self.config.get('chemotaxis_bias', 0.5))
        self.chemotaxis_steps = 0
        self.spatial_module = None
        # Tumour lactic acid blunts T and NK killing (Fischer 2007, Brand
        # 2016); read off the lactate field at the effector's position.
        self.lactate_max_suppression = float(
            self.config.get('lactate_max_suppression', DEFAULT_LACTATE_MAX_SUPPRESSION))
        # IFN-gamma secretion into the spatial field. Activated CD8 T
        # cells and NK cells are the sources (Brand 2016 measures both
        # arms by their IFN-gamma output); macrophages are not. The rate
        # is per cell per hour in the field's own [0, 1] units and is an
        # ESTIMATE: no per-cell secretion rate was sourced, and only the
        # RATIO of secretion to consumption sets the field's shape.
        self.ifn_gamma_secretion_per_h = float(
            self.config.get('ifn_gamma_secretion_per_h', 1.0))
        self.ifn_gamma_sources = 0

        # Per-lineage patrol speed, um/min. patrol_speed above is the
        # speed of any lineage with nothing more specific. Precedence: an
        # explicit 'lineage_patrol_speed' entry (a calibration sweep must
        # be able to pin a speed), then a simulation-grade value from the
        # entity library, then patrol_speed. The library is read for this
        # one field only. The same rows carry detection radius, kill
        # probability and exhaustion rate, but those are model constructs
        # this module calibrates, and they stay on config. Two other
        # speeds remain hardcoded and are NOT governed by this: the chase
        # speed (ImmuneCell.speed) and the ingestion archetypes'.
        self.lineage_patrol_speed: Dict[str, float] = {
            lineage: float(speed) for lineage, speed in
            (self.config.get('lineage_patrol_speed') or {}).items()
        }
        #: lineage -> where its patrol speed came from: 'config', the
        #: library row with the value's grade and citation, or why the
        #: library had nothing usable (and patrol_speed applies).
        self.patrol_speed_source: Dict[str, str] = {
            lineage: 'config' for lineage in self.lineage_patrol_speed
        }
        self.library_params = bool(self.config.get('library_params', True))
        # Read here rather than in initialize(), which reset() re-runs.
        for lineage in LINEAGE_ENTITY:
            self._patrol_speed_for(lineage)

        # How long a contact lasts, per lineage, in minutes: lethal (contact
        # to the target's death) and non-lethal (contact to detachment).
        # Same precedence as the patrol speed: an explicit
        # 'lethal_contact_minutes' / 'nonlethal_contact_minutes' entry, then
        # a simulation-grade library value, then the illustrative default.
        self._contact_minutes: Dict[Tuple[str, str], float] = {}
        self.contact_time_source: Dict[str, Dict[str, str]] = {}
        for lineage in LINEAGE_ENTITY:
            for lethal in (True, False):
                self._contact_minutes_for(lineage, lethal)
        #: Hours of simulated time this module has stepped through. Contacts
        #: resolve against it.
        self.clock_h = 0.0
        # Baseline per-encounter kill probability for the innate
        # lineages, and the fallback for an immune cell of an
        # unrecognized type. It is NOT a T-cell fallback: the comment
        # here used to claim it covered "a T cell engaging a cancer cell
        # with no MHC-I-displayed neoantigens", which is unreachable --
        # _recognize returns True for a T cell only together with a
        # match, and active_tcr_match is cleared only together with
        # `activated`. Instrumenting the three branches of
        # _target_kill_probability across the whole suite recorded 29
        # calls, all 29 on the T-cell Hill path and none on this one.
        # Kept as the per-lineage default (and because
        # gpu/orchestrator's immune path reads module.kill_probability),
        # so every existing config keeps working unchanged.
        self.kill_probability = self.config.get('kill_probability', 0.8)

        # ── Innate arm: per-lineage parameters ──────────────────────
        # NK cells and macrophages used to share this one flat number,
        # read at a single site. They are different cells with
        # different effector mechanisms, and validation/calibrator.py
        # has declared `nk_kill_probability` as an immune-module
        # parameter all along with nothing on this side reading it.
        # They used to fall back to that 0.8, which made the innate arm 92-98%
        # of all kills on the slab. Now each falls back to its own calibrated
        # per-contact number (kill_calibration; both ESTIMATE with a range),
        # unless a config names a shared 'kill_probability' outright, which
        # keeps every config that did so behaving as it did.
        shared = self.config.get('kill_probability')
        self.nk_kill_probability = float(self.config.get(
            'nk_kill_probability',
            shared if shared is not None else NK_KILL_PER_CONTACT.value))
        self.macrophage_kill_probability = float(self.config.get(
            'macrophage_kill_probability',
            shared if shared is not None
            else MACROPHAGE_KILL_PER_CONTACT.value))
        # What licenses a macrophage to eat a tumour cell at all. The
        # per-contact number above is the rate against a cell that an
        # antibody has marked AND whose CD47 signal is blocked; a run
        # that supplies neither leaves the macrophage the unprompted
        # fraction of it, which the measurement puts at zero (Dooling
        # 2023, PMID 37095318). Both are run-level, like
        # checkpoint_block: 'tumour_opsonisation' stands for a
        # tumour-targeting antibody's coverage, 'cd47_block' for an
        # anti-CD47 / anti-SIRPa agent.
        self.tumour_opsonisation = float(
            self.config.get('tumour_opsonisation', 0.0))
        self.cd47_block = float(self.config.get('cd47_block', 0.0))
        self.macrophage_unprompted_fraction = float(self.config.get(
            'macrophage_unprompted_fraction',
            MACROPHAGE_UNPROMPTED_FRACTION.value))
        for _name in ('tumour_opsonisation', 'cd47_block',
                      'macrophage_unprompted_fraction'):
            if not 0.0 <= getattr(self, _name) <= 1.0:
                raise ValueError(
                    f"{_name} is a fraction between 0 and 1, "
                    f"not {getattr(self, _name)!r}")
        # T-cell kills integrate sublethal perforin hits (Weigelin 2021).
        # False restores one Bernoulli draw of the Hill rule per contact.
        self.tcell_additive_cytotoxicity = bool(
            self.config.get('tcell_additive_cytotoxicity', True))
        self.tcell_hits_per_contact = float(self.config.get(
            'tcell_hits_per_contact', HITS_PER_CONTACT.value))
        self.tcell_lethal_damage = float(self.config.get(
            'tcell_lethal_damage', LETHAL_DAMAGE.value))
        #: Perforin hits delivered, and kills they caused, over the run.
        self.total_perforin_hits = 0
        # The legacy NK step rule's threshold, lifted out of the middle
        # of _recognize where it was a bare 0.4 literal. Used only when
        # no patient class-I typing is on record. It has no source.
        self.nk_missing_self_threshold = float(
            self.config.get(
                'nk_missing_self_threshold', DEFAULT_MISSING_SELF_THRESHOLD,
            )
        )
        # Deadband on the integrated NK signal. 0.0 is the pure balance
        # model: kill when activation exceeds inhibition.
        self.nk_activation_threshold = float(
            self.config.get(
                'nk_activation_threshold', DEFAULT_ACTIVATION_THRESHOLD,
            )
        )
        # Without a patient typing the NK arm used to read class I
        # exactly twice: a step at the unsourced 0.4 above, and then a
        # FLAT kill rate. Measured on the shipped 12 h Baseline slab
        # run, cancer MHC-I spanned 0.3367-0.4160 with 80 of 128 cells
        # inside 0.05 of that step, and which side the population fell
        # on changed with the peptide scorer. Graded missing self
        # (Karre 1986) is now the default on that path, using the same
        # arithmetic as the typed one. False restores the step, the way
        # tcell_additive_cytotoxicity=False restores the old T-cell
        # draw. NB this makes nk_kill_probability a MAXIMUM here, which
        # is what it already meant whenever a typing was on record.
        self.nk_graded_missing_self = bool(
            self.config.get('nk_graded_missing_self', True)
        )
        # Ceiling of the graded curve: the rate against a maximally
        # stressed, class-I-null target. A DIFFERENT quantity from
        # nk_kill_probability, which is the flat rate against a typical
        # target -- see NK_GRADED_CEILING for why one constant cannot
        # be both, and for the measurement that fixes this value.
        #
        # An EXPLICIT nk_kill_probability still wins when no ceiling is
        # given. Without that fallback the older knob would silently
        # become a no-op on the graded path, and validation/calibrator.py
        # tunes it by name -- it would have gone on optimising a number
        # that no longer reached the kill decision.
        if 'nk_graded_ceiling' in self.config:
            ceiling = self.config['nk_graded_ceiling']
        elif 'nk_kill_probability' in self.config:
            ceiling = self.config['nk_kill_probability']
        else:
            ceiling = NK_GRADED_CEILING.value
        self.nk_graded_ceiling = float(ceiling)
        # PD-1 "don't eat me" gate on phagocytosis (Gordon et al.,
        # Nature 2017). 0.0 restores the previous flat behaviour.
        self.macrophage_pd1_max_suppression = float(
            self.config.get(
                'macrophage_pd1_max_suppression', DEFAULT_PD1_MAX_SUPPRESSION,
            )
        )
        # KIR-HLA receptor balance. Resolved from the patient's class-I
        # typing; stays None when there is none, which leaves the legacy
        # step rule in place rather than inventing a genotype.
        self._nk_licensing: Optional[NKLicensingProfile] = None
        # Dedicated stream for drawing each NK clone's KIR identity. It
        # is deliberately NOT numpy's global stream: drawing from that
        # would shift every downstream roll and silently perturb the
        # closed-loop T-cell test's reproducibility.
        self._nk_rng = np.random.default_rng(int(self.config.get('nk_seed', 0)))
        self._resolve_nk_licensing()

        # ── Macrophage M1/M2 polarization ──────────────────────
        # Driven each step by local IFN-gamma toward M1 and by local
        # IL-10 / TGF-beta / hypoxia toward M2. Cell-grained sampling in
        # the manner of spatial/ecm_barrier.ecm_density_at: there is no
        # diffusion solver here, and none is claimed -- the claim is the
        # gating, not the concentration field.
        self.macrophage_polarization_enabled = bool(self.config.get(
            'macrophage_polarization_enabled', True))
        self.polarization_tau_hours = float(self.config.get(
            'polarization_tau_hours', DEFAULT_TAU_HOURS))
        self.macrophage_kill_span = float(self.config.get(
            'macrophage_kill_span', DEFAULT_KILL_SPAN))
        self.cytokine_sampling_radius = float(self.config.get(
            'cytokine_sampling_radius', DEFAULT_CYTOKINE_RADIUS_UM))
        self.cytokine_saturation_count = float(self.config.get(
            'cytokine_saturation_count', DEFAULT_CYTOKINE_SATURATION_COUNT))
        # Above this polarization a macrophage stops recognizing
        # targets: an M2 macrophage is pro-tumour, not tumoricidal. The
        # default is on the far side of M0, so an unpolarized macrophage
        # still recognizes everything exactly as `return True` did.
        self.macrophage_recognition_max_polarization = float(self.config.get(
            'macrophage_recognition_max_polarization', 0.5))
        # Arginase-mediated M2 suppression of T cells, composing
        # multiplicatively with the exhaustion and sympathetic gates.
        self.arginase_max_suppression = float(self.config.get(
            'arginase_max_suppression', DEFAULT_ARGINASE_MAX_SUPPRESSION))

        # Initial macrophage polarization. None means UNMEASURED, which
        # is the honest default and exactly what
        # twin_config.to_simulation_params() emits for an unmeasured
        # immune profile. The 'm2_fraction' key that method already
        # emits is accepted here, closing plumbing that had a producer
        # and no consumer. A number supplied here is reported as
        # patient-measured ONLY when the caller also passes
        # measured=True; otherwise it is reported as a configured
        # assumption. Note that nothing in this platform measures an
        # M1/M2 ratio for any patient today: the only runtime path to
        # CellStateClassifier ends at generate_synthetic_expression(),
        # which plants the M2 markers it then rediscovers. Seeding a
        # simulated polarization from that number would walk back the
        # hardening that made twin_config report "unknown".
        m2_fraction = self.config.get(
            'macrophage_m2_fraction', self.config.get('m2_fraction', None))
        self.macrophage_m2_fraction = (
            None if m2_fraction is None else float(m2_fraction))
        # A population mix of M1 / M0 / M2, drawn PER CELL. A fraction of
        # cells in each state is what a deconvolution reports, so each
        # macrophage is drawn into one, at that state's endpoint, and the
        # cytokine drive moves it from there. Takes precedence over
        # macrophage_m2_fraction, which seeds a compartment mean. Its own
        # stream, so drawing it moves no other roll.
        mix = self.config.get('macrophage_polarization_mix')
        self.macrophage_polarization_mix = (
            None if mix is None else {k: float(v) for k, v in mix.items()})
        self.macrophage_polarization_source = self.config.get(
            'macrophage_polarization_source')
        self._polarization_rng = np.random.default_rng(
            int(self.config.get('macrophage_seed', 0)))
        self._recruit_rng = np.random.default_rng(
            int(self.config.get('recruit_seed', 0)))
        self.immune_profile_measured = bool(self.config.get('measured', False))
        # ── Regulatory T cells ─────────────────────────────────────
        # 'treg_fraction' and 't_cell_initial_exhaustion' were the two
        # keys to_simulation_params emitted and nothing read. The
        # comment that stood here said so: "They stay producer-only,
        # and that is a known gap rather than an oversight." Both are
        # consumed HERE now -- which is half of it. No shipped preset
        # sets either key and to_simulation_params() still reaches no
        # engine (its only two non-test callers are a download button
        # and a st.json expander in _pages/28_digital_twin.py), so the
        # route a run has today is an explicit
        # EngineRunner(overrides={'immune': {...}}). There is no path
        # from a patient's measured profile. See the "What is and is
        # not connected" section of treg_suppression.py.
        #
        # A Treg load does not get a fourth copy of the arginase /
        # sympathetic / lactate gate shape. It scales the CYTOLYTIC
        # CAPACITY of a T-cell contact -- the perforin and granzyme
        # expression TGF-beta represses (Thomas & Massague 2005,
        # PMID 16286245), which is the mechanism by which Tregs
        # abolished CD8 cytotoxicity in vivo while leaving expansion
        # and IFN-gamma intact (Chen 2005, PMID 15623559). See
        # engine/py/immune/treg_suppression.py, which also records the
        # measurement that ruled out the costimulation route (the
        # existing ICB-rescue term is largest at ZERO costimulation, so
        # a Treg routed through it would INCREASE killing by 29.5%
        # under full blockade) and the measurement that ruled out MDSCs.
        #
        # None means UNMEASURED and is the default, because nothing in
        # this platform measures a Treg fraction for any patient today.
        # None and 0.0 both give a multiplier of exactly 1.0, so every
        # existing configuration is a provable no-op.
        treg = self.config.get('treg_fraction', None)
        self.treg_fraction = None if treg is None else float(treg)
        self.treg_max_cytolytic_loss = float(self.config.get(
            'treg_max_cytolytic_loss', TREG_MAX_CYTOLYTIC_LOSS.value))
        self.treg_ratio_full_suppression = float(self.config.get(
            'treg_ratio_full_suppression',
            TREG_RATIO_FULL_SUPPRESSION.value))

        # ── T cells already exhausted when the run starts ──────────
        # Applied as a FRACTION OF CLONES to seed in the PD-1-hi state,
        # not as a mean exhaustion score -- see the units note in
        # twin_config.to_simulation_params, which emitted the wrong one
        # of its two exhaustion fields under this key. What arrives is a
        # fraction of CELLS (the classifier's exhausted_fraction) and it
        # is applied to CLONES, drawn uniformly and unweighted by
        # clone_frequency, so it is a cohort-level dose and not a
        # per-cell measurement; within one run its realisation is nearly
        # binary because best_match takes the argmax clone. The full
        # note is in tcr_repertoire._seed_initial_exhaustion.
        #
        # Measured, before this was wired: the exhaustion multiplier was
        # exactly 1.0 at all 53,388 instrumented T-cell contacts across
        # 27 slab runs, because EXHAUSTION_ONSET_HOURS is 10 days and no
        # preset runs that long. So a patient measured to have an
        # exhausted infiltrate reached no run at all, and this key is
        # the only route by which that measurement can. It adds no new
        # constant: the fraction is the patient's, and the 0.1 residual
        # cytotoxicity of an exhausted clone was already sourced
        # (Dolina 2021, EXHAUSTION_KILL_MULTIPLIER).
        initial_exh = self.config.get('t_cell_initial_exhaustion', None)
        self.t_cell_initial_exhaustion = (
            None if initial_exh is None else float(initial_exh))

        # TCR-pMHC matching for T cells (Upgrade 2). The repertoire is
        # patient-specific; seed is stable so the closed-loop test can
        # reproduce a recognized match.
        self.tcr_repertoire_size = int(self.config.get('tcr_repertoire_size', 1000))
        self.tcr_recognition_threshold = float(
            self.config.get('tcr_recognition_threshold', 0.7)
        )
        self.tcr_seed = int(self.config.get('tcr_seed', 0))
        # How recognition is decided. 'hash' is the shipped gate, which
        # was measured to recognise every peptide at any realistic
        # repertoire size -- see the SPECIFICITY notes in
        # tcr_repertoire. 'cognate' recognises only peptides this
        # repertoire has been assigned clones for, which is what makes
        # one target distinguishable from another.
        # STILL THE HASH GATE, and this is the measurement that keeps it
        # there rather than inertia.
        #
        # The hash gate decides both halves of recognition with SHA-256:
        # receptor and pMHC are embedded as hash-seeded random unit
        # vectors, so the best match over a repertoire is an order
        # statistic of noise whose size depends on the clone count and
        # nothing else. It recognises all 50 of the demo patient's
        # predicted neoantigens, 200 random 9-mers, a non-mutant self
        # peptide, and a peptide on an INVENTED HLA allele, and predicted
        # binding never enters -- the same peptide scores identically at
        # 1 nM and at 50,000 nM. It should go.
        #
        # MEASURED 2026-12-10, twice, over the 26 test files that hold
        # assertions depending on recognition breadth:
        #
        #   flip alone                        34 failures / 13 files
        #   flip + target_the_displayed_peptides   35 failures / 14 files
        #
        # The assignment did not help, and the reason is not a stale pin.
        # mhc1_displayed_peptides is populated DURING a run -- the
        # mutation path extends it, escape events re-filter it -- so an
        # assignment made once in EngineRunner.build() sees only what a
        # patient's founder cells display at t=0. A run driven by
        # transformation rather than a patient displays nothing then,
        # assigns nothing, and under the cognate gate recognises nothing:
        # test_escape_is_selected_not_imposed drops from (4, 37) kills to
        # (0, 0).
        #
        # So flipping this needs the assignment to be CONTINUOUS (on
        # PEPTIDE_PRESENTED, or re-resolved at recognition) rather than a
        # snapshot. Until then the flip trades a saturated gate for a
        # blind one, and a blind gate is worse: it looks like an immune
        # system and kills nothing.
        self.tcr_specificity = str(
            self.config.get('tcr_specificity', SPECIFICITY_HASH))
        # Whether a peptide's predicted binding affinity scales how much
        # of the target's class I carries it, and so how strong the kill
        # signal is. See mhc_loading.occupancy_from_ic50.
        #
        # OFF BY DEFAULT, and the reason is now measured on both
        # settings rather than cautious.
        #
        # Why it is tempting to turn on: in a ring run on the demo
        # patient, 976 of the 1048 displayed peptide-MHC pairs (93.1%)
        # are weak binders by the loader's own 50 nM cut, median IC50
        # 168.7 nM, median occupancy 0.457. With this off the engine
        # scores all 976 as though they bound as tightly as a 50 nM
        # peptide. The default is NOT neutral: it is wrong in the
        # generous direction and every kill count it produces is an
        # overestimate.
        #
        # Why it is nevertheless off. Turned on and measured 2026-11-28,
        # Immunotherapy on the slab, 12 h, seeds 1-3: the preset stops
        # controlling the tumour. Cancer 120 -> 159/164/160 against
        # 113/87/100 with it off, which is about the untreated growth
        # rate; T-cell kills fall 47/57/61 -> 18/16/15 and the T-cell
        # share of kills drops from 67/67/73% to 50/44/37%, so
        # "under anti-PD1 the T cells do most of the killing" stops
        # being true.
        #
        # That is the SIGN of the simulated treatment effect changing,
        # and it is decided by the effective peptide concentration,
        # which has no source -- 50 nM is ours. An unsourced number must
        # not decide whether the modelled drug works. Two further
        # reasons not to read the flip as a fix: the engine's TCR gate
        # recognises every peptide regardless of IC50 and every T cell
        # is tumour-reactive by default, so these errors were partly
        # cancelling and removing one leaves the others; and while
        # tumour growth under checkpoint blockade does match prostate
        # cancer clinically, that agreement is qualitative and cannot
        # license the magnitude that produced it.
        #
        # PUT TO THE TESLA TABLE, 2026-12-08. The recipe this comment
        # used to give -- "score the ranking against it, then set this
        # from data" -- WAS WRONG, and measurably so. Occupancy is
        # monotone in affinity for every concentration, so AUROC on the
        # 608 labels is 0.7302503905 at 0.01 nM and at 1,000,000 nM
        # alike. Ranking cannot see the parameter; scoring it would have
        # produced a number and licensed nothing.
        #
        # Fitting the recognition RATE does see it. The affinity
        # dependence is confirmed against the constant-rate null this
        # flag implements when off (2dlogL = 21.0, 1 df), and the
        # concentration is bounded ABOVE at 100 nM, with 50 nM inside
        # the interval. See validation/occupancy_calibrated_against_tesla.
        #
        # THAT IS NOT A LICENCE TO TURN THIS ON, and the direction is
        # why: the likelihood keeps rising as the concentration falls,
        # so the data prefer a STEEPER falloff than 50 nM gives -- lower
        # occupancy for weak binders, a LARGER effect on the kill
        # signal, and the sign flip described above at least as
        # pronounced. The calibration bounds the knob; it does not
        # settle whether the modelled drug should work. The gate that
        # recognises every peptide regardless of IC50 is still the
        # bigger error and is still unfixed.
        #
        # Pass peptide_occupancy=True to use it deliberately.
        self.peptide_occupancy_enabled = bool(
            self.config.get('peptide_occupancy', False))
        # The peptides this patient's T cells are specific for, by
        # sequence. Only used under 'cognate'; a run that names none
        # recognises nothing, which is the honest reading of a
        # repertoire with no cognate clone rather than a silent
        # fallback to the saturated gate.
        targets = self.config.get('tcell_target_peptides') or ()
        if isinstance(targets, str):
            raise ValueError(
                "tcell_target_peptides is a sequence of peptide "
                "sequences, not one string")
        self.tcell_target_peptides = tuple(str(t) for t in targets)
        if (self.tcell_target_peptides
                and self.tcr_specificity != SPECIFICITY_COGNATE):
            raise ValueError(
                "tcell_target_peptides needs "
                f"tcr_specificity={SPECIFICITY_COGNATE!r}: under the "
                "hash gate every peptide is already recognised, so "
                "naming a target would change nothing")
        # NOT A PRECURSOR FREQUENCY, and the distinction matters because
        # the obvious reading is wrong. Recognition is a property of the
        # REPERTOIRE, not of a T cell: _recognize calls
        # best_match(presentation) and passes no immune cell, so ONE
        # assigned clone makes every tumour-reactive T cell recognise that
        # peptide. Raising this number does not raise the share of T cells
        # that can see the tumour.
        #
        # What it does change is WHICH clone answers: _cognate_match takes
        # the most abundant assigned clone, so the number only decides
        # whose exhaustion counter the engagements land on.
        #
        # The share of intratumoral CD8 T cells that recognise the tumour
        # is a different parameter with its own source:
        # kill_calibration.TCELL_TUMOUR_REACTIVE_FRACTION (Scheper 2019,
        # PMID 30510250, ~10% and in two of four patients none), reached
        # through tcell_tumour_reactive_fraction. Sourcing a naive
        # precursor frequency onto THIS key -- Alanio 2010 measured 0.6 to
        # 5.3 per million naive CD8s in blood -- would be a category error
        # twice over: wrong compartment, and wrong mechanism.
        self.tcell_target_clones = int(
            self.config.get('tcell_target_clones', 1))
        # Exhaustion on a clock (days of antigen exposure, Philip 2017),
        # not on a count of contacts shared by every T cell of a clone.
        # None restores the count rule.
        onset = self.config.get('tcell_exhaustion_onset_hours',
                                EXHAUSTION_ONSET_HOURS)
        self.tcell_exhaustion_onset_hours = (
            None if onset is None else float(onset))
        # Costimulation strength on the tumor side. Real tumors
        # downregulate CD80/CD86; we leave this exposed for sensitivity
        # studies (immunotherapy ON / OFF).
        self.costimulation = float(self.config.get('costimulation', 0.6))
        self.checkpoint_block = float(self.config.get('checkpoint_block', 0.0))

        # Sympathetic / β2-adrenergic axis (Upgrade 7). Patient
        # chronic-stress proxy + propranolol-style β-blocker rescue.
        # See engine/py/immune/sympathetic.py for the rationale.
        self.stress_level = float(self.config.get('stress_level', 0.0))
        self.beta_blocker = float(self.config.get('beta_blocker', 0.0))
        self.sympathetic_max_suppression = float(
            self.config.get('sympathetic_max_suppression', DEFAULT_MAX_SUPPRESSION)
        )
        self._tcr_repertoire: Optional[TCRRepertoire] = None

        # ── T-cell clonal expansion ───────────────────────────────
        # OFF by default. Every pinned outcome in the suite was measured
        # with T cells that never divided, and the numbers behind this
        # mechanism are mouse lymph node in acute infection (see
        # engine/py/immune/tcell_expansion.py), so switching it on is a
        # decision to be taken against a measurement, not a default to
        # inherit silently.
        self.tcell_expansion_enabled = bool(
            self.config.get('tcell_expansion_enabled', False))
        self.tcell_division_hours = float(
            self.config.get('tcell_division_hours', DIVISION_HOURS.value))
        self.tcell_program_divisions = int(
            self.config.get('tcell_program_divisions',
                            PROGRAM_DIVISIONS.value))
        #: Daughter placement draws from its OWN stream, so turning
        #: expansion on cannot reorder the shared stream that every
        #: recognition and kill roll reads. With the flag off nothing
        #: here is drawn at all and the run is bit-identical.
        self._expansion_rng = np.random.default_rng(
            self.config.get('expansion_seed', 0x54434558))

        # Statistics
        self.total_kills = 0
        self.total_perforin_hits = 0
        #: A separate stream for the granule draw, so recording the cost
        #: of a kill cannot move the simulation that produced it.
        self._granule_rng = np.random.default_rng(
            self.config.get('granule_seed', 0x6D616E))
        #: Granules shed across every kill this run. The sourced rule is
        #: that a killing cell sheds a few and stays loaded, so this
        #: growing while the reserves stay non-zero is the expected
        #: shape; reserves hitting zero would mean cells are emptying
        #: themselves, which the measurement says they do not.
        self.total_granules_released = 0
        # How many targets one NK cell kills before it is spent, and how
        # long it stays spent. On by default; False restores the
        # unlimited serial killer every run had before 2026-11-12.
        self.nk_serial_kill_limit = bool(
            self.config.get('nk_serial_kill_limit', True))
        self.nk_serial_kills_mean = float(self.config.get(
            'nk_serial_kills_mean', NK_SERIAL_KILLS_MEAN.value))
        self.nk_recovery_hours = float(_or_default(
            self.config.get('nk_recovery_hours'), NK_RECOVERY_HOURS.value))
        #: Its own stream, so drawing a capacity does not shift the
        #: shared one that recognition and contacts consume.
        self._nk_capacity_rng = np.random.default_rng(
            self.config.get('nk_capacity_seed', 0x4E4B))
        #: Times an NK cell ran out and went quiet.
        self.total_nk_spent = 0
        # What share of T cells recognise the tumour. None (the default)
        # is the historical behaviour: all of them. See
        # kill_calibration.TCELL_TUMOUR_REACTIVE_FRACTION.
        fraction = self.config.get('tcell_tumour_reactive_fraction')
        if fraction is not None and not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(
                "tcell_tumour_reactive_fraction is a share of T cells and "
                f"must be between 0 and 1, not {fraction!r}")
        self.tcell_tumour_reactive_fraction = (
            None if fraction is None else float(fraction))
        # Seeded FROM the run's seed without consuming it. A fixed seed
        # here made the same T cells reactive in every run: four seeds of
        # the week-long demo configuration each had exactly 1 reactive T
        # cell of 19, so the seeds were not sampling the one thing this
        # setting adds. Reading the global generator's state draws
        # nothing from it, so recognition and contact times are unmoved.
        reactive_seed = self.config.get('tcell_reactive_seed')
        if reactive_seed is None:
            reactive_seed = int(np.random.get_state()[1][:4].sum()) ^ 0x544352
        self._tcell_reactive_rng = np.random.default_rng(reactive_seed)
        self.total_tcell_kills = 0
        self.total_activations = 0
        self.total_recruited = 0
        self.total_tcr_recognitions = 0
        # Cumulative count of clones that have transitioned from PD-1-lo
        # precursor to PD-1-hi exhausted during this run.
        self.total_exhaustion_transitions = 0
        #: Divisions completed by T cells, and how many distinct cells
        #: ever started a program (the founders those divisions came
        #: from). Both stay 0 while expansion is off.
        self.total_tcell_divisions = 0
        self.total_expansion_founders = 0

        # Where the infiltrate starts.
        #
        # 'window' is the historical scatter and what every preset
        # before TissueSlab uses: uniform over a fixed
        # 100 x 100 x 20 um box about the domain centre, chosen for the
        # ring the cellular module seeds. On the 165 x 156 x 63 um slab
        # that window would leave the whole periphery unpatrolled.
        #
        # 'slab' scatters through the slab volume instead, sized from
        # cognisom.modules.tissue_slab.SLAB_SPEC -- the same spec the
        # cellular module fills and the vascular module perfuses.
        self.seeding = str(self.config.get('seeding', 'window'))
        self.slab_overrides = dict(self.config.get('slab', {}) or {})
        self.section_overrides = dict(self.config.get('section', {}) or {})

        # Reference to cellular module (for target cells)
        self.cellular_module = None
    
    def initialize(self):
        """Initialize immune system"""
        print("  Creating immune cell population...")
        
        # One sampler for all three lineages, so 'slab' seeding reaches
        # every one of them. The 'window' branch keeps the original
        # three np.random.uniform draws per cell, in the original x, y, z
        # order and the original T -> NK -> macrophage cell order, so a
        # seeded run of any pre-existing preset is unchanged.
        scatter = self._slab_scatter()
        placed = 0

        def _next_position():
            nonlocal placed
            if scatter is not None:
                position = scatter[placed]
            else:
                position = [
                    np.random.uniform(50, 150),
                    np.random.uniform(50, 150),
                    np.random.uniform(40, 60),
                ]
            placed += 1
            return position

        # Create T cells (patrol tissue)
        for i in range(self.n_t_cells):
            self.add_immune_cell(
                position=_next_position(),
                cell_type='T_cell'
            )

        # Create NK cells
        for i in range(self.n_nk_cells):
            self.add_immune_cell(
                position=_next_position(),
                cell_type='NK_cell'
            )

        # Create macrophages
        for i in range(self.n_macrophages):
            self.add_immune_cell(
                position=_next_position(),
                cell_type='macrophage'
            )

        # Build the patient TCR repertoire (Upgrade 2). Same scorer the
        # closed-loop test relies on; reproducible from tcr_seed.
        self._tcr_repertoire = TCRRepertoire(
            size=self.tcr_repertoire_size,
            recognition_threshold=self.tcr_recognition_threshold,
            seed=self.tcr_seed,
            exhaustion_onset_hours=self.tcell_exhaustion_onset_hours,
            initial_exhausted_fraction=self.t_cell_initial_exhaustion,
            specificity=self.tcr_specificity,
        )
        for peptide in self.tcell_target_peptides:
            self._tcr_repertoire.assign_cognate(
                peptide, n_clones=self.tcell_target_clones)

        # Subscribe to events
        self.subscribe(EventTypes.CELL_TRANSFORMED, self.on_cell_transformed)
        self.subscribe(EventTypes.CELL_DIVIDED, self.on_cell_divided)

        print(f"    ✓ {self.n_t_cells} T cells")
        print(f"    ✓ {self.n_nk_cells} NK cells")
        print(f"    ✓ {self.n_macrophages} macrophages")
        print(f"    ✓ TCR repertoire: {self.tcr_repertoire_size} clones "
              f"(threshold={self.tcr_recognition_threshold})")
        self._announce_nk_licensing()
    
    def _slab_scatter(self):
        """Seed positions spread through the tissue volume, or None.

        Returns an (N, 3) array covering all three lineages in seeding
        order when ``seeding`` is 'slab' or 'section', and None for the
        historical window scatter. Both volume layouts scatter the same
        way -- uniformly in the tissue's box, inset from its faces --
        because the infiltrate's ARRANGEMENT is not something either
        layout measures. The section measures where the tissue is, not
        where its leukocytes are, so inferring an immune arrangement
        from it would be a claim the data does not carry.
        """
        layout = self._layout_box()
        if layout is None:
            return None
        lo, hi, spec = layout
        if self.seeding == 'slab':
            from cognisom.modules.tissue_slab import rng_from, scatter_in_box
        else:
            from cognisom.modules.tissue_slab import scatter_in_box
            from cognisom.modules.tissue_section import rng_from

        n_total = self.n_t_cells + self.n_nk_cells + self.n_macrophages
        return scatter_in_box(
            n_total, lo, hi,
            inset=spec['immune_inset'],
            rng=rng_from(spec['seed']),
        )

    def _layout_box(self):
        """``(lo, hi, spec)`` of the volume layout being run, else None.

        The nominal box the cellular module fills, derived from the
        shared spec because the modules are initialised independently.
        None for the historical 'window' seeding, which has no layout.
        """
        if self.seeding == 'slab':
            from cognisom.modules.tissue_slab import slab_bounds, slab_spec
            spec = slab_spec(**self.slab_overrides)
            lo, hi = slab_bounds(
                spec['n_normal'], spec['n_cancer'],
                spacing=spec['spacing'],
                layers=spec['layers'],
                center=spec['center'],
            )
        elif self.seeding == 'section':
            from cognisom.modules.tissue_section import (
                section_bounds, section_spec,
            )
            spec = section_spec(**self.section_overrides)
            lo, hi = section_bounds(
                spec['n_normal'], spec['n_cancer'],
                section=spec['section'],
                window=spec['window'],
                bin_um=spec['bin_um'],
                spacing=spec['spacing'],
                jitter=spec['jitter'],
                center=spec['center'],
            )
        else:
            return None
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float), spec

    #: Where an immune cell may be when no volume layout is being run:
    #: the box the ring presets have always used, kept so they do not move.
    WINDOW_ROAMING_BOX = (np.array([20.0, 20.0, 20.0]),
                          np.array([180.0, 180.0, 80.0]))

    def _roaming_box(self):
        """``(lo, hi)`` an immune cell is kept inside this step.

        This was one hard-coded box, 20-180 x 20-180 x 20-80 um, sized
        for the ring. The section layout is 243 um wide and its cells
        reach 0-260 um once jittered and grown, so on that layout the
        infiltrate could not enter the outer 38% of the area. Measured on
        the public demo (section, seed 7, 72 h): by hour 15 all 120
        immune cells were pinned against the box wall, each locked on one
        of five cancer cells 5.1 um away against a 5.0 um kill radius --
        never in contact, so never released -- and not one kill was made
        in the remaining 57 hours.

        So a volume layout is roamed over its whole extent: the nominal
        box, widened to wherever cells actually are, because jitter and
        division put cells outside the nominal box and a cell the
        infiltrate cannot reach is exactly the defect.
        """
        nominal = getattr(self, '_nominal_box', False)
        if nominal is False:
            layout = self._layout_box()
            nominal = None if layout is None else (layout[0], layout[1])
            self._nominal_box = nominal
        if nominal is None:
            return self.WINDOW_ROAMING_BOX
        lo, hi = nominal
        extent = self._cell_index.extent()
        if extent is not None:
            lo = np.minimum(lo, extent[0])
            hi = np.maximum(hi, extent[1])
        return lo, hi

    _POLARIZATION_ENDPOINT = {'M1': -1.0, 'M0': 0.0, 'M2': 1.0}

    def _initial_macrophage_polarization(self) -> float:
        """One macrophage's starting polarization: drawn from the mix, else
        the compartment mean of macrophage_m2_fraction, else M0."""
        mix = self.macrophage_polarization_mix
        if not mix:
            return initial_polarization(self.macrophage_m2_fraction)
        states = sorted(mix)
        weights = np.array([mix[k] for k in states], dtype=float)
        state = states[int(self._polarization_rng.choice(
            len(states), p=weights / weights.sum()))]
        return self._POLARIZATION_ENDPOINT[state]

    def add_immune_cell(self, position, cell_type):
        """Add immune cell"""
        cell_id = self.next_immune_id
        self.next_immune_id += 1
        
        cell = ImmuneCell(
            cell_id=cell_id,
            position=np.array(position, dtype=np.float32),
            cell_type=cell_type,
            # Seeded here rather than in initialize() so a macrophage
            # recruited mid-run starts from the same compartment mean.
            # A population fraction constrains the compartment MEAN,
            # not any individual cell; the per-cell cytokine drive then
            # diverges them.
            polarization=(
                self._initial_macrophage_polarization()
                if cell_type == 'macrophage' else 0.0
            ),
        )

        # Draw this NK clone's inhibitory-KIR identity once, here, from
        # the patient's compartment. Averaging the compartment inside
        # the per-encounter roll instead would make every NK cell the
        # average NK cell: measured, that erased missing self end to
        # end, because an unlicensed subset with no cognate ligand fires
        # at any MHC-I level and so every NK cell engaged every target.
        if cell_type == 'NK_cell' and self._nk_licensing is not None:
            cell.kir_subset = draw_kir_subset(
                self._nk_licensing, self._nk_rng,
            ).receptor.value

        if cell_type == 'NK_cell' and self.nk_serial_kill_limit:
            cell.serial_kill_capacity = self._draw_nk_capacity()
        if (cell_type == 'T_cell'
                and self.tcell_tumour_reactive_fraction is not None):
            cell.tumour_reactive = bool(
                self._tcell_reactive_rng.random()
                < self.tcell_tumour_reactive_fraction)

        self._patrol_speed_for(cell_type)
        # The granules it is loaded with, from the library. None where
        # the library has no sourced count, which is the honest answer
        # for a macrophage and a helper T cell and is not zero.
        reserve = self._lytic_reserve(cell_type)
        if reserve is not None:
            cell.lytic_granules = float(reserve)
        self.immune_cells[cell_id] = cell
        return cell_id
    
    def set_spatial_module(self, spatial_module):
        """Link to the spatial module: patrol follows one of its fields,
        and activated effectors become sources of another."""
        self.spatial_module = spatial_module
        register = getattr(spatial_module, 'register_secretion', None)
        if register is not None and self.ifn_gamma_secretion_per_h > 0.0:
            register('ifn_gamma', self.ifn_gamma_sources_now)

    def ifn_gamma_sources_now(self):
        """``(position, rate)`` for every activated effector in tissue.

        Called by the spatial module after it clears the field's terms,
        so a cell that has disengaged or left stops secreting with no
        bookkeeping here. Activated CD8 T cells and NK cells only --
        Brand et al. 2016 (PMID 27641098) read both arms by their
        IFN-gamma output; a resting cell contributes nothing, which
        makes this exactly zero in a run where nothing is activated.
        """
        rate = self.ifn_gamma_secretion_per_h
        sources = []
        for cell in self.immune_cells.values():
            if cell.in_blood or not cell.activated:
                continue
            if cell.cell_type not in ('T_cell', 'NK_cell'):
                continue
            sources.append((cell.position, rate))
        self.ifn_gamma_sources = len(sources)
        return sources

    def _chemotaxis_gradient_field(self):
        if self.spatial_module is None or self.chemotaxis_bias <= 0.0:
            return None
        return (getattr(self.spatial_module, 'fields', None) or {}).get(
            self.chemotaxis_field)

    def set_cellular_module(self, cellular_module):
        """Link to cellular module for target access"""
        self.cellular_module = cellular_module

    def target_the_displayed_peptides(
            self, limit: Optional[int] = None) -> Dict[str, Any]:
        """Give the repertoire clones for the peptides the tumour displays.

        THE MISSING WIRE. ``tcell_target_peptides`` was the only way to
        tell this module which neoantigen its T cells are specific for,
        and nothing outside this file ever set it -- it defaulted to ``()``
        in every run. Meanwhile the pipeline predicts, scores and ranks
        this patient's neoantigens, and the cancer cells carry them in
        ``mhc1_displayed_peptides``. Two finished halves, no connection:
        the same shape as the molecular link ``_link_modules`` documents.

        So the targets are read from what the tumour is ACTUALLY
        displaying rather than passed in by hand. Ranked by
        ``presentation_score``, which is the score the TESLA benchmark
        measured this pipeline's ranking on -- not a new choice.

        Returns what happened, including the inert case, because "no
        clone was assigned" is a result worth reading.

        INERT UNDER THE HASH GATE, on purpose. ``assign_cognate`` refuses
        there (the hash gate already recognises everything, so an
        assignment would promise a targeting experiment and deliver
        nothing), and the shipped default is still ``hash``. This method
        therefore changes no existing run: it reports that it did
        nothing, and why. Flipping the default is a separate change with
        its own re-baseline.
        """
        report: Dict[str, Any] = {
            "specificity": self.tcr_specificity,
            "targeted": {},
            "peptides_displayed": 0,
            "clones_per_peptide": self.tcell_target_clones,
            "reason": "",
        }
        if self._tcr_repertoire is None:
            report["reason"] = "no TCR repertoire on this module"
            return report
        if self.cellular_module is None:
            report["reason"] = ("no cellular module linked, so there are no "
                                "cells to read a displayed peptide from")
            return report

        # Best presentation per distinct sequence: one peptide displayed
        # by many cells is one target, and the strongest presentation of
        # it is the one that decides its rank.
        best: Dict[str, float] = {}
        for cell in self.cellular_module.cells.values():
            if cell.cell_type != 'cancer':
                continue
            for pres in getattr(cell, 'mhc1_displayed_peptides', []) or []:
                seq = str(pres.peptide.sequence)
                score = float(pres.presentation_score)
                if score > best.get(seq, -1.0):
                    best[seq] = score
        report["peptides_displayed"] = len(best)
        if not best:
            report["reason"] = "no cancer cell is displaying a peptide"
            return report

        if self.tcr_specificity != SPECIFICITY_COGNATE:
            report["reason"] = (
                f"tcr_specificity={self.tcr_specificity!r}: the hash gate "
                "already recognises every peptide, so assigning clones "
                "would change nothing. Nothing was assigned.")
            return report

        ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
        if limit is not None:
            ranked = ranked[:int(limit)]
        for seq, score in ranked:
            ids = self._tcr_repertoire.assign_cognate(
                seq, n_clones=self.tcell_target_clones)
            report["targeted"][seq] = {"clones": list(ids),
                                       "presentation_score": score}
        return report

    def set_stress(
        self,
        stress_level: Optional[float] = None,
        beta_blocker: Optional[float] = None,
    ) -> SympatheticState:
        """Runtime control of the sympathetic axis.

        Update one or both knobs (``stress_level``, ``beta_blocker``)
        and return the resulting SympatheticState snapshot. Useful for
        treatment-arm experiments: e.g., run the engine, then call
        ``imm.set_stress(beta_blocker=1.0)`` mid-run to model the
        addition of propranolol.
        """
        if stress_level is not None:
            self.stress_level = float(stress_level)
        if beta_blocker is not None:
            self.beta_blocker = float(beta_blocker)
        return self.get_sympathetic_state()

    def get_sympathetic_state(self) -> SympatheticState:
        """Current SympatheticState given module configuration."""
        return sympathetic_state(
            self.stress_level,
            self.beta_blocker,
            max_suppression=self.sympathetic_max_suppression,
        )

    # ── Innate arm: NK receptor balance ─────────────────────────────

    def _resolve_nk_licensing(self) -> Optional[NKLicensingProfile]:
        """Resolve this patient's NK licensing profile, or leave it off.

        Two inputs, in order of precedence:

        ``patient_hla``
            An explicit class-I allele list. Treated as UNMEASURED
            unless ``patient_hla_measured`` is also set, so a
            hand-written panel never passes for a typing.
        ``patient_id``
            Looked up in ``hla_typer.MEASURED_HLA_TYPINGS``, which holds
            only types actually determined from a patient's reads. An id
            with no measured typing leaves the receptor model OFF and
            the legacy step rule in place. It deliberately does NOT fall
            back to a synthetic or population-default profile: an NK
            licensing prediction built on invented alleles would be
            indistinguishable from one built on real reads, and the
            whole point of this path is that it is the one place a real
            patient measurement reaches the innate simulation.

        ``kir_genes`` supplies a real KIR genotype if one exists.
        Otherwise gene content is a published carrier-frequency prior,
        flagged ``is_patient_specific=False`` -- nothing in this
        platform can type KIR (OptiType types HLA).

        An allele on neither record raises UnknownAlleleError out of the
        constructor rather than being dropped, because a dropped allele
        silently removes a ligand group and so silently unlicenses an
        NK subset.
        """
        alleles = self.config.get('patient_hla')
        measured = bool(self.config.get('patient_hla_measured', False))
        source = 'config:patient_hla'

        if not alleles:
            patient_id = self.config.get('patient_id')
            if patient_id:
                # Lazy import: the modules layer may depend on genomics,
                # but engine/py must not, and nk_receptor lives there.
                from cognisom.genomics.hla_typer import (
                    measured_typing_for,
                )
                # Through the helper, not a bare dict .get(): the same
                # sample is known as HCC1395 and as SEQC2, and a bare get
                # left the NK receptor balance off for one of its names.
                typing = measured_typing_for(patient_id)
                if typing is None:
                    logger.info(
                        "no measured HLA typing for patient_id %r; the NK "
                        "receptor balance stays off and the legacy "
                        "missing-self step rule (threshold %.2f) applies",
                        patient_id, self.nk_missing_self_threshold,
                    )
                    return None
                alleles = list(typing.alleles)
                measured = True
                source = f"measured:{patient_id}:{typing.source}"

        if not alleles:
            return None

        # Fail soft on an allele the ligand map does not cover. Refusing to
        # guess a ligand group is right, but raising out of module
        # construction turns one unrecognised allele into a dead engine --
        # and this resolver runs for every patient, including demo ones.
        try:
            hla = hla_ligand_profile(
                alleles, is_patient_specific=measured, source=source,
            )
        except UnknownAlleleError as exc:
            logger.warning(
                "NK receptor balance stays OFF: %s. The legacy missing-self "
                "step rule (threshold %.2f) applies instead. Add the allele "
                "to the ligand map in engine/py/immune/nk_receptor.py to "
                "enable the receptor model for this patient.",
                exc, self.nk_missing_self_threshold,
            )
            return None

        kir_genes = self.config.get('kir_genes')
        self._nk_licensing = licensing_profile(
            hla,
            genotyped_kir(kir_genes) if kir_genes else None,
            unlicensed_responsiveness=float(self.config.get(
                'nk_unlicensed_responsiveness', UNLICENSED_RESPONSIVENESS,
            )),
        )
        return self._nk_licensing

    def get_nk_licensing_profile(self) -> Optional[NKLicensingProfile]:
        """The resolved NK licensing profile, or None if no HLA is known."""
        return self._nk_licensing

    def _announce_nk_licensing(self) -> None:
        """Report the resolved licensing profile once, at initialization.

        Emits NK_LICENSING_RESOLVED only when a typing exists. The
        absence of the event is itself the signal that the innate arm is
        running the legacy rule.
        """
        if self._nk_licensing is None:
            print(f"    - NK receptor balance: OFF (no patient class-I "
                  f"typing on record); legacy missing-self step at "
                  f"{self.nk_missing_self_threshold}")
            return
        prof = self._nk_licensing
        groups = ', '.join(g.value for g in prof.hla.groups) or 'none'
        print(f"    ✓ NK KIR-HLA balance: ligand groups [{groups}], "
              f"{prof.licensed_fraction:.0%} of the compartment licensed "
              f"(HLA {'measured' if prof.hla.is_patient_specific else 'unmeasured'}, "
              f"KIR {'genotyped' if prof.kir.is_patient_specific else 'population prior'})")
        self.emit_event(EventTypes.NK_LICENSING_RESOLVED, prof.as_dict())

    def _nk_decision(self, immune_cell, target_cell):
        """Decompose one NK-target encounter under the receptor balance.

        Per CLONE when the NK agent carries a drawn KIR identity, which
        every NK cell created through add_immune_cell does while a
        licensing profile is resolved. Falls back to the compartment
        expectation for an agent built outside that path.

        Activating signal runs on the target's per-cell mutation count,
        which the simulation actually computes; MICA/MICB/ULBP induction
        by the ATM/ATR DNA-damage response (Gasser et al., Nature 2005)
        is the mechanism, and a DNA-damage state variable on CellState
        would be the right driver. There isn't one yet, and the two
        available proxies are weak: S-phase occupancy is ~0 at demo
        timescales, and hypoxia saturates without the vascular module in
        the run. So mutation count is the honest stand-in and is named
        as such rather than dressed up as a stress-ligand field.
        """
        kwargs = dict(
            # mhc1_surface, not mhc1_expression: what an arriving killer
            # finds is the clone's level TIMES the hypoxic factor for
            # where the cell is standing. The two are equal unless
            # `mhc1_hypoxia` is on, so this is a no-op by default. The
            # getattr chain keeps the duck-typed targets the tests build
            # working -- a fixture cell with only mhc1_expression still
            # reads correctly.
            mhc1_expression=getattr(
                target_cell, 'mhc1_surface',
                getattr(target_cell, 'mhc1_expression', 1.0)),
            n_mutations=len(getattr(target_cell, 'mutations', None) or ()),
            # The CEILING, not the flat rate. This path has always been
            # graded, so it always wanted the ceiling; passing the flat
            # typical rate here meant that supplying a patient's HLA
            # typing CUT NK killing about threefold against an
            # otherwise identical run, which is the opposite of what
            # adding a real measurement should do.
            max_kill_probability=self.nk_graded_ceiling,
            activation_threshold=self.nk_activation_threshold,
        )
        name = getattr(immune_cell, 'kir_subset', None)
        subset = (self._nk_licensing.subset_for(name)
                  if name is not None else None)
        if subset is not None:
            return nk_clone_decision(subset, **kwargs)
        return nk_decision(self._nk_licensing, **kwargs)

    def _nk_model_name(self) -> str:
        """Which NK rule actually ran, for a run to report.

        Three distinct rules now, and a reader of a saved run must be
        able to tell them apart: a typed patient's receptor balance, the
        graded population-prior gradient, and the legacy step. The step
        is no longer the default, so a run that reports it was asked
        for it.
        """
        if self._nk_licensing is not None:
            return 'kir_hla_balance'
        if self.nk_graded_missing_self:
            return 'graded_missing_self_prior'
        return 'missing_self_threshold'

    def _nk_untyped_decision(self, target_cell):
        """One NK-target encounter with NO class-I typing on record.

        Graded missing self over a population-prior inhibitory avidity.
        Deliberately takes no immune cell: without a typing there are no
        licensed subsets to draw an identity from, so every NK agent
        reads the same prior and the decision is a function of the
        TARGET alone. Engagement and rate come from one call, so the
        two cannot disagree about the same encounter.
        """
        return untyped_missing_self_decision(
            # mhc1_surface: see _nk_decision. No-op unless
            # `mhc1_hypoxia` is on.
            mhc1_expression=getattr(target_cell, 'mhc1_surface',
                               getattr(target_cell, 'mhc1_expression', 1.0)),
            n_mutations=len(getattr(target_cell, 'mutations', None) or ()),
            max_kill_probability=self.nk_graded_ceiling,
            activation_threshold=self.nk_activation_threshold,
        )

    def _nk_kill_probability(self, immune_cell, target_cell) -> float:
        """Per-encounter NK kill probability for this clone and target."""
        if self._nk_licensing is None:
            if self.nk_graded_missing_self:
                return self._nk_untyped_decision(target_cell).kill_probability
            return self.nk_kill_probability
        return self._nk_decision(immune_cell, target_cell).kill_probability

    def macrophage_licence(self) -> float:
        """Share of the phagocytic rate this run's macrophages may use."""
        return phagocytic_licence(
            opsonisation=self.tumour_opsonisation,
            cd47_block=self.cd47_block,
            unprompted=self.macrophage_unprompted_fraction,
        )

    def _macrophage_kill_probability(
        self, target_cell, immune_cell: Optional[ImmuneCell] = None,
    ) -> float:
        """Per-encounter phagocytic probability: PD-1 gate x polarization.

        Two independent mechanisms compose multiplicatively, one reading
        the TARGET and one reading the EFFECTOR.

        Target side -- tumour PD-L1 engaging macrophage PD-1 suppresses
        phagocytosis, and checkpoint blockade relieves it (Gordon et
        al., Nature 2017, 545:495-499). ``pdl1_expression`` is exactly
        0.0 on a cell that neither IFN-gamma from an activated T cell
        nor an oncogenic driver has touched, and the gate is then the
        configured baseline to the bit.

        Effector side -- M1 macrophages are more tumoricidal than M2
        (Mills CD et al., J Immunol 2000; Mantovani A et al., Trends
        Immunol 2002; Qian BZ & Pollard JW, Cell 2010). ``kill_factor``
        is exactly 1.0 at M0, so an unpolarized macrophage keeps the
        baseline unchanged.

        Both factors are therefore exact identities at the untouched
        default state, which is what makes this a provable no-op on the
        existing baseline and a real effect in a PD-L1-high or
        M2-skewed TME. ``immune_cell`` is optional so a caller with only
        a target in hand still gets the target-side gate.
        """
        p = phagocytosis_probability(
            baseline=(self.macrophage_kill_probability
                      * self.macrophage_licence()),
            pdl1_expression=getattr(target_cell, 'pdl1_expression', 0.0),
            checkpoint_block=self.checkpoint_block,
            max_suppression=self.macrophage_pd1_max_suppression,
        )
        if immune_cell is None:
            return p
        return min(1.0, p * macrophage_kill_factor(
            getattr(immune_cell, 'polarization', 0.0),
            span=self.macrophage_kill_span,
        ))

    def classify_tme(self, **kwargs) -> TMEClassification:
        """Classify the current tumor microenvironment into Teng's
        4-type scheme (Cancer Res 2015) and emit a TME_CLASSIFIED
        event with the result.

        Reads cancer cells from the linked cellular module and immune
        cells from this module's population. Keyword args are forwarded
        to ``engine.py.immune.tme_classifier.classify_tme`` so callers
        can override TIL / PD-L1 thresholds at the call site.

        Returns the TMEClassification dataclass; also emits a
        TME_CLASSIFIED event whose data dict contains the resolved
        ``tme_type`` (as a string), TIL / PD-L1 counts, and the
        clinical-readout fields ``predicted_icb_response`` and
        ``description``.
        """
        if self.cellular_module is None:
            raise RuntimeError(
                "ImmuneModule.classify_tme requires a linked cellular "
                "module; call set_cellular_module() first."
            )
        cancer_cells = [
            c for c in self.cellular_module.cells.values()
            if c.cell_type == 'cancer' and c.alive
        ]
        immune_cells = list(self.immune_cells.values())
        result = _classify_tme(cancer_cells, immune_cells, **kwargs)

        self.emit_event(EventTypes.TME_CLASSIFIED, {
            'tme_type': result.tme_type.value,
            'n_cancer_cells': result.n_cancer_cells,
            'n_til': result.n_til,
            'til_ratio': result.til_ratio,
            'pdl1_positive_fraction': result.pdl1_positive_fraction,
            'mean_ecm_density': result.mean_ecm_density,
            'ecm_excluded': result.ecm_excluded,
            'predicted_icb_response': result.predicted_icb_response,
            'description': result.description,
        })
        return result

    def update(self, dt: float):
        """Update immune system"""
        self._advance_clock(dt)
        if not self.cellular_module:
            return
        
        # Get cancer cells from cellular module
        cancer_cells = {cid: cell for cid, cell in self.cellular_module.cells.items()
                       if cell.cell_type == 'cancer' and cell.alive}

        # Spatial index over the targets, rebuilt once per step.
        #
        # Both target searches below -- _target_within_reach and the
        # detection pass -- were O(n_cancer) per immune cell, so the
        # module's cost grew as immune x cancer. Measured over a 3x
        # slab: k = 1.85 against vascular's 1.37, the only near-
        # quadratic term in the engine and the one that stops a large
        # run. It is NOT the largest cost at a few thousand cells
        # (16.8% against vascular's 49.7%); it overtakes at roughly
        # 19,000 and dominates well before a million.
        #
        # The index is an ACCELERATOR, never the decider: it narrows
        # candidates and the exact `norm(...) < radius` test still
        # chooses, in the dict's insertion order, because the detection
        # loop breaks on the FIRST recognised cell and _recognize both
        # consumes the shared RNG stream and mutates the target. A
        # tree-ordered scan would pick a different cell and move every
        # pinned number in the suite. See _targets_near.
        self._cell_index = _CellIndex(self.cellular_module.cells)
        roam_lo, roam_hi = self._roaming_box()

        for immune_id, immune_cell in list(self.immune_cells.items()):
            if immune_cell.in_blood:
                continue

            # M1/M2 polarization drifts toward its local cytokine set
            # point every step, whether or not the macrophage is
            # engaged. tau is 24 h, so at dt = 0.01 h one step closes
            # 1/2400 of the gap: the mechanism is real but slow, and a
            # 2 h demo run moves a macrophage only about 8% of the way
            # to its target. That is the timescale of macrophage
            # repolarization, not a defect -- if it needs to be visible
            # in a demo, the run duration is what should change.
            if (immune_cell.cell_type == 'macrophage'
                    and self.macrophage_polarization_enabled):
                self._update_polarization(immune_cell, dt)

            # Patrol (random walk), unless this cell is ENGAGED.
            #
            # `activated` is the engagement test and it is the whole test:
            # it is set only where a target is RECOGNISED (see the detection
            # pass below) and cleared only by _release, whose docstring says
            # what it means -- "the effector disengages and patrols again".
            # A lymphocyte does arrest on contact, but the arrest is
            # conditional on recognition; a contact that does not recognise
            # is transient, and the cell detaches and keeps scanning.
            #
            # This used to carry a second gate, `_target_within_reach`,
            # which suppressed patrol whenever ANY cancer cell sat inside
            # the sensing radius whether or not the cell engaged it. In a
            # packed section that is almost always true, so the gate was a
            # permanent latch: a cell that drifted next to a tumour cell it
            # could not recognise never moved again. MEASURED over a 24 h
            # Immunotherapy section run, 480 steps, 59,478 immune-cell-steps:
            #
            #     blocked by `activated` (engaged)   10,490   17.6%
            #     blocked by proximity alone         47,476   79.8%
            #     actually patrolled                  1,512    2.5%
            #
            # So the immune compartment was immobile 97.5% of the time, and
            # four fifths of that was cells parked beside targets they had
            # already declined. Every patrol that did run moved its cell
            # (1,512 of 1,512) -- the movement code was never the problem.
            #
            # The gate's stated reason was real, though, and removing it
            # alone was not enough: detection used to run AFTER the move,
            # so a patrolling cell could step off a target it would have
            # recognised. That showed up immediately -- killing in the
            # controlled arenas collapsed, one of them from 13 kills to 2,
            # because effectors walked away from the cells they had been
            # placed on.
            #
            # So the order is now SCAN, THEN MOVE. The detection pass
            # below runs from where the cell actually is at the start of
            # the step, and the patrol at the END of this branch happens
            # only if nothing was recognised. A cell that recognises a
            # target arrests on it; a cell that recognises nothing walks
            # on. The step cap in _patrol still bounds one step by the
            # cell's own sensing radius.
            if not immune_cell.activated:
                # ECM barrier (Upgrade 6): the stromal density at the
                # T cell's position compresses its effective sensing
                # radius. In a fully fibrotic region a T cell may have
                # functionally zero detection range, even though
                # antigens are present nearby.
                local_ecm = self.cellular_module.ecm_density_at(
                    immune_cell.position
                )
                effective_detection = detection_attenuation(
                    immune_cell.detection_radius, local_ecm,
                )

                # Look for cancer cells. The index returns exactly the
                # targets the unindexed scan would have reached, in the
                # same dict order, already filtered to those strictly
                # inside effective_detection -- so the break below still
                # takes the first RECOGNISED one, and _recognize is
                # called on the same cells in the same sequence.
                # A spent NK cell looks at nothing: it walks on.
                for cancer_id in (() if self._is_spent(immune_cell) else
                                  self._cell_index.candidates_within(
                        immune_cell.position, effective_detection)):
                    cancer_cell = cancer_cells.get(cancer_id)
                    if cancer_cell is None:
                        continue          # not cancer, or already killed
                    distance = np.linalg.norm(
                        immune_cell.position - cancer_cell.position)
                    if distance >= effective_detection:
                        continue          # the exact test, unchanged
                    recognized, tcr_match = self._recognize(
                        immune_cell, cancer_cell
                    )
                    if recognized:
                        immune_cell.activated = True
                        immune_cell.target_cell_id = cancer_id
                        immune_cell.active_tcr_match = tcr_match
                        self.total_activations += 1
                        if tcr_match is not None:
                            self.total_tcr_recognitions += 1
                            # Adaptive PD-L1 induction (Type I TME
                            # mechanism): an activated TCR-pMHC
                            # engagement releases IFN-gamma, which
                            # paramedically up-regulates PD-L1 on
                            # the target tumor cell. Bumped per
                            # engagement, clamped to 1.0.
                            cancer_cell.pdl1_expression = float(min(
                                1.0,
                                cancer_cell.pdl1_expression + 0.5,
                            ))
                            # Exhaustion is counted per contact, in
                            # _engage: recognition happens at sensing
                            # range, and the TCR engages its pMHC only
                            # once the cells touch.

                        self.emit_event(EventTypes.IMMUNE_ACTIVATED, {
                            'immune_id': immune_id,
                            'immune_type': immune_cell.cell_type,
                            'target_id': cancer_id,
                            'position': immune_cell.position.tolist(),
                            'tcr_id': (
                                tcr_match.tcr.tcr_id if tcr_match else None
                            ),
                            'affinity': (
                                tcr_match.affinity if tcr_match else None
                            ),
                        })
                        break

                # Nothing recognised -- walk on. This is the serial
                # scanning the proximity gate used to prevent, and it is
                # placed after the detection pass so that a cell sitting
                # on a target it CAN see engages it instead of wandering
                # off first.
                if not immune_cell.activated:
                    self._patrol(immune_cell, dt)
            
            # Attack target
            else:
                if immune_cell.target_cell_id in cancer_cells:
                    target = cancer_cells[immune_cell.target_cell_id]

                    # Move toward target
                    direction = target.position - immune_cell.position
                    distance = np.linalg.norm(direction)

                    if distance > 0:
                        # ECM barrier (Upgrade 6) attenuates the T
                        # cell's speed at its current position. The
                        # stromal density on the path matters most;
                        # we sample at the T cell, which is the
                        # cheapest first-order approximation.
                        local_ecm = (
                            self.cellular_module.ecm_density_at(
                                immune_cell.position
                            )
                        )
                        effective_speed = motility_attenuation(
                            immune_cell.speed, local_ecm,
                        )
                        direction = direction / distance
                        immune_cell.velocity = direction * effective_speed
                        immune_cell.position += chase_displacement(
                            direction, distance, effective_speed, dt,
                        )
                    
                    # Kill if close enough. T cells with a TCR match use
                    # the closed-loop kill_probability(affinity, mhc,
                    # costim); NK uses the KIR-HLA receptor balance (or
                    # its own flat baseline with no typing on record)
                    # and macrophages the PD-1-gated phagocytic
                    # probability.
                    if distance < immune_cell.kill_radius:
                        self._engage(immune_cell, target, cancer_cells)
                else:
                    # Target lost, deactivate
                    self._release(immune_cell)
            
            # Keep in bounds
            immune_cell.position = np.clip(immune_cell.position, roam_lo, roam_hi)

        # Clonal expansion, after every cell has been stepped so that a
        # daughter born this step is not itself stepped in the same one.
        self._expand_tcells()
    
    def _expand_tcells(self) -> None:
        """Divide the T cells whose program says a division is due.

        Off unless ``tcell_expansion_enabled``; with it off this returns
        before drawing anything, so a run is bit-identical to one from
        before the mechanism existed.

        An exhausted clone does not divide (Philip 2017's fixed,
        non-rescuable state). Suppression deliberately does NOT appear
        here: Chen 2005, the paper the engine's Treg term comes from,
        measured expansion unchanged while cytotoxicity fell, so a Treg
        gate on division would contradict its own source. See
        engine/py/immune/tcell_expansion.py.
        """
        if not self.tcell_expansion_enabled:
            return
        # list(): daughters are added to the dict inside the loop.
        for cell in list(self.immune_cells.values()):
            if cell.cell_type != 'T_cell' or cell.in_blood:
                continue
            if cell.first_engaged_h is None:
                continue
            due = divisions_due(
                cell.first_engaged_h, cell.divisions_done, self.clock_h,
                cycle_h=self.tcell_division_hours,
                program_divisions=self.tcell_program_divisions,
            )
            if due <= 0:
                continue
            # An exhausted clone is spent, and asking the repertoire is
            # the only way to see a transition that happened after the
            # match was taken -- see _live_is_exhausted.
            if (cell.active_tcr_match is not None
                    and self._live_is_exhausted(cell.active_tcr_match)):
                continue
            for _ in range(due):
                self._divide_tcell(cell)

    def _divide_tcell(self, parent: ImmuneCell) -> None:
        """One division: the daughter inherits the clone's program.

        `divisions_done` advances on BOTH cells and the daughter's clock
        restarts from now, so a lineage completes the program's rounds
        rather than each new cell starting a fresh seven.
        """
        offset = self._expansion_rng.normal(0.0, 5.0, 3)
        daughter_id = self.add_immune_cell(
            np.asarray(parent.position, dtype=float) + offset, 'T_cell')
        daughter = self.immune_cells[daughter_id]
        parent.divisions_done += 1
        daughter.divisions_done = parent.divisions_done
        # Reactivity belongs to the clone, so it is inherited, not redrawn.
        daughter.tumour_reactive = parent.tumour_reactive
        daughter.first_engaged_h = self.clock_h
        # The daughter carries the clone's antigen experience: it is the
        # progeny of a cell that recognised, so it is already an
        # effector of that clone rather than a fresh naive cell.
        daughter.active_tcr_match = parent.active_tcr_match
        daughter.activated = False
        daughter.target_cell_id = None
        self.total_tcell_divisions += 1
        # TCELL_DIVIDED, not CELL_DIVIDED: see the event's own comment.
        self.emit_event(EventTypes.TCELL_DIVIDED, {
            'cell_id': parent.cell_id,
            'daughter_id': daughter_id,
            'cell_type': 'T_cell',
            'position': daughter.position.tolist(),
            'divisions_done': parent.divisions_done,
        })

    def _advance_clock(self, dt: float) -> None:
        """Advance the module clock contacts resolve against (hours)."""
        self.clock_h += dt

    def _engage(self, immune_cell: ImmuneCell, target, cancer_cells) -> None:
        """One step of an effector in contact with its target.

        A contact is an encounter with one outcome, decided when it begins.
        It kills with the per-contact probability _target_kill_probability
        gives -- the T-cell Hill rule, the NK receptor balance, the
        macrophage PD-1 gate -- and it lasts a time drawn from the lineage's
        measured contact duration: an exponential with the mean of its
        lethal contact (contact to the target's death) or its non-lethal one
        (contact to detachment). When the time is up, a lethal contact kills
        the target and a non-lethal one ends with the effector letting go,
        free to sense and engage again -- so killing that needs repeated
        contacts emerges from repeated tries, as imaging of CTLs in tumours
        shows it does (PMID:34471116).

        This replaced a roll of the same probability on every step of
        contact. That made the kill rate per hour a function of dt -- at up
        to 0.8 per roll a cell killed within a step or two of touching,
        whatever the step was -- and the T-cell exhaustion counter, which
        counted steps of contact against a threshold of five encounters,
        exhausted a clone after three minutes on one target at dt = 0.01 h.
        """
        now = self.clock_h
        if immune_cell.contact_ends_at is None:
            self._register_tcr_engagement(immune_cell)
            p_kill = self._target_kill_probability(immune_cell, target)
            if (self.tcell_additive_cytotoxicity
                    and immune_cell.cell_type == 'T_cell'
                    and immune_cell.active_tcr_match is not None):
                immune_cell.contact_lethal = self._deliver_perforin_hits(
                    target, p_kill, now)
            else:
                immune_cell.contact_lethal = bool(np.random.random() < p_kill)
            minutes = self._contact_minutes_for(
                immune_cell.cell_type, immune_cell.contact_lethal)
            immune_cell.contact_ends_at = (
                now + np.random.exponential(minutes) / MINUTES_PER_HOUR)
            return
        if now < immune_cell.contact_ends_at:
            return
        if immune_cell.contact_lethal:
            # CANCER_KILLED is queued, so the cellular module removes the
            # target only when the step ends. Take it out of this step's
            # snapshot now, or a second cell reaching it in the same step
            # kills it again -- two kills, two events, one death -- and a
            # third detects it and activates on a corpse.
            cancer_cells.pop(immune_cell.target_cell_id, None)
            self._kill_target(immune_cell, target)
        else:
            self._release(immune_cell)

    def _deliver_perforin_hits(self, target, hill_probability: float,
                               now: float) -> bool:
        """Add one T-cell contact's perforin hits to the target's damage.

        Weigelin 2021: against solid tumour cells a CTL contact rarely
        kills on its own; sublethal hits from successive CTLs add up and
        decay between them. The Hill rule's output scales the hit rate.
        Returns whether the target's damage has reached lethal.
        """
        _mean, hits = contact_hits(hill_probability, np.random.poisson,
                                   self.tcell_hits_per_contact)
        damage = damage_now(getattr(target, 'cytotoxic_damage', 0.0),
                            getattr(target, 'cytotoxic_damage_at_h', now),
                            now) + hits
        target.cytotoxic_damage = damage
        target.cytotoxic_damage_at_h = now
        self.total_perforin_hits += hits
        return damage >= self.tcell_lethal_damage

    def _release(self, immune_cell: ImmuneCell) -> None:
        """End an engagement: the effector disengages and patrols again."""
        immune_cell.activated = False
        immune_cell.target_cell_id = None
        immune_cell.active_tcr_match = None
        immune_cell.contact_ends_at = None
        immune_cell.contact_lethal = False

    def _register_tcr_engagement(self, immune_cell: ImmuneCell) -> None:
        """Count one TCR-pMHC engagement for a T cell's clone.

        Once per contact. Chronic antigen exposure is repeated contact
        with a target that does not die, which is what drives a clone from
        PD-1-lo precursor to PD-1-hi exhausted (Dolina et al. 2021).
        """
        if (immune_cell.cell_type != 'T_cell'
                or immune_cell.active_tcr_match is None):
            return
        match = immune_cell.active_tcr_match
        # The first recognition, and only the first, starts this cell's
        # proliferative program. Set here rather than in the expansion
        # pass because this is the one place that means "this T cell has
        # seen its antigen"; it is never cleared, because the program
        # runs without further antigen (PMID 11323695, PMID 11323696).
        if immune_cell.first_engaged_h is None:
            immune_cell.first_engaged_h = self.clock_h
            self.total_expansion_founders += 1
        tcr_id = match.tcr.tcr_id
        new_count, did_exhaust = self._tcr_repertoire.register_engagement(
            tcr_id, now_h=self.clock_h)
        if did_exhaust:
            self.total_exhaustion_transitions += 1
            pres = match.presentation
            self.emit_event(
                EventTypes.TCELL_EXHAUSTED,
                {
                    'tcr_id': tcr_id,
                    'cdr3': match.tcr.cdr3,
                    'encounter_count': new_count,
                    'target_id': immune_cell.target_cell_id,
                    'peptide': pres.peptide.sequence,
                    'mutation': pres.peptide.mutation_label,
                    # The exhausted T cell's own coordinate, read HERE
                    # rather than looked up later: InteractionRecorder
                    # copies the payload's position and never resolves
                    # one after the fact, because a cell's current
                    # position is the wrong answer for something that
                    # happened forty frames ago. Without this the event
                    # was recorded with position=None and no marker
                    # could ever be placed for it, whatever style it was
                    # given.
                    'position': immune_cell.position.tolist(),
                },
            )

    def _contact_minutes_for(self, lineage: str, lethal: bool) -> float:
        """Mean contact duration for ``lineage``, in minutes, read once."""
        field_name = CONTACT_FIELDS[0] if lethal else CONTACT_FIELDS[1]
        key = (lineage, field_name)
        minutes = self._contact_minutes.get(key)
        if minutes is not None:
            return minutes
        configured = (self.config.get(field_name) or {}).get(lineage)
        if configured is not None:
            minutes, note = float(configured), 'config'
        else:
            minutes, note = self._read_library_contact_minutes(lineage, field_name)
        self._contact_minutes[key] = minutes
        self.contact_time_source.setdefault(lineage, {})[field_name] = note
        return minutes

    #: Granules a cytotoxic cell sheds per target killed, and the floor
    #: it keeps. Measured on primary human NK cells: 2-4 degranulation
    #: events per target, about 10% of the reserve released per target
    #: and about 1% required (PMID 29592963). A killing cell sheds ~6 of
    #: 63 and stays loaded -- it does not empty itself, which is why one
    #: NK cell kills serially.
    GRANULES_PER_KILL = (2, 4)

    def _lytic_reserve(self, lineage: str) -> Optional[float]:
        """Granules this lineage carries, from the library, or None.

        None means the lineage has no sourced granule count -- which is
        the answer for a macrophage and for a helper T cell, and is not
        the same as zero.
        """
        if not self.library_params:
            return None
        try:
            from cognisom.genomics import parameter_resolver
            resolver = parameter_resolver.shared_resolver()
        except Exception as exc:                        # pragma: no cover
            logger.debug("entity library unavailable (%s)", exc)
            return None
        if resolver is None:
            return None
        name, entity_type = LINEAGE_ENTITY.get(lineage, (lineage, 'immune_cell'))
        pv, _note = resolver.sourced_value(name, entity_type,
                                           'lytic_granule_count')
        return float(pv.value) if pv is not None else None

    def _kill_route(self, immune_cell: "ImmuneCell") -> str:
        """Which of the two killing routes this cell used.

        A cytotoxic lymphocyte kills by granule exocytosis -- perforin
        opens the target membrane and granzyme B goes through it -- or
        through a death receptor, FasL on the killer engaging Fas on the
        target. They converge on caspase-3.

        The library holds both sets of molecules now. What it cannot
        decide is which route a given contact used, and nothing in this
        model distinguishes them: the kill is one Bernoulli draw. So this
        reports the route a cell is EQUIPPED for, from whether it carries
        a granule reserve, and says so rather than implying the model
        chose.
        """
        if getattr(immune_cell, 'lytic_granules', None):
            return 'granule_exocytosis'
        if immune_cell.cell_type in ('T_cell', 'NK_cell'):
            return 'death_receptor'
        return 'unresolved'

    def _read_library_contact_minutes(self, lineage: str, field_name: str):
        """(minutes, note): the library's value if it is evidence, else the default."""
        default = (DEFAULT_LETHAL_CONTACT_MIN if field_name == CONTACT_FIELDS[0]
                   else DEFAULT_NONLETHAL_CONTACT_MIN)
        if not self.library_params:
            return default, 'default (library_params=False)'
        try:
            from cognisom.genomics import parameter_resolver
            resolver = parameter_resolver.shared_resolver()
        except Exception as exc:                        # pragma: no cover
            logger.warning("entity library unavailable (%s)", exc)
            resolver = None
        if resolver is None:
            return default, 'default (library unavailable)'
        name, entity_type = LINEAGE_ENTITY.get(lineage, (lineage, 'immune_cell'))
        pv, note = resolver.sourced_value(name, entity_type, field_name)
        if pv is None:
            return default, f"default (illustrative); {name}: {note}"
        return float(pv.value), f"{name}: {note}"

    def _target_within_reach(self, immune_cell: ImmuneCell, cancer_cells) -> bool:
        """Is a cancer cell already inside this cell's sensing radius?

        Used to arrest migration before the random walk carries a cell off a
        target it is in contact with. Deliberately geometric and cheap: it
        asks only "is something there", not "do I recognise it" -- a cell
        pauses to inspect what it bumps into, and recognition is decided
        immediately afterwards by the detection pass.
        """
        reach = float(getattr(immune_cell, 'detection_radius', 0.0) or 0.0)
        if reach <= 0.0 or not cancer_cells:
            return False
        index = getattr(self, '_cell_index', None)
        if index is None:
            # Called outside update() -- tests construct a module and
            # ask directly. Fall back to the scan.
            candidates = cancer_cells.values()
        else:
            # Order is irrelevant here: this asks only whether anything
            # is in reach, so the same SET is enough.
            candidates = (cancer_cells[cid] for cid
                          in index.candidates_within(immune_cell.position, reach)
                          if cid in cancer_cells)
        for cancer_cell in candidates:
            if np.linalg.norm(
                    immune_cell.position - cancer_cell.position) < reach:
                return True
        return False

    def _patrol_speed_for(self, lineage: str) -> float:
        """Patrol speed of ``lineage`` in um/min, reading the library once.

        Called for every patrol step, so after the first call for a
        lineage it is dictionary lookups only. Cells built outside
        add_immune_cell (the ingestion bridge constructs ImmuneCell
        directly) are resolved here on their first step.
        """
        speed = self.lineage_patrol_speed.get(lineage)
        if speed is not None:
            return speed
        if lineage not in self.patrol_speed_source:
            self.patrol_speed_source[lineage] = (
                self._read_library_patrol_speed(lineage)
            )
            return self.lineage_patrol_speed.get(lineage, self.patrol_speed)
        return self.patrol_speed

    def _read_library_patrol_speed(self, lineage: str) -> str:
        """Take ``lineage``'s migration speed from the library if it is evidence.

        Returns the note recorded in patrol_speed_source. The resolver
        passes a value only at simulation grade (never a PLACEHOLDER --
        the cell_type Macrophage row's stamped 0.5 um/min would otherwise
        slow every macrophage tenfold) and only in the spec's unit, um/min,
        which is the unit patrol_speed is quoted in; the hour-step
        conversion happens once, in _patrol. Fails soft: a deploy without
        the library still constructs an engine.
        """
        if not self.library_params:
            return 'library not consulted (library_params=False)'
        try:
            from cognisom.genomics import parameter_resolver
            resolver = parameter_resolver.shared_resolver()
        except Exception as exc:                        # pragma: no cover
            logger.warning("entity library unavailable (%s)", exc)
            resolver = None
        if resolver is None:
            return 'library unavailable'
        name, entity_type = LINEAGE_ENTITY.get(lineage, (lineage, 'immune_cell'))
        pv, note = resolver.sourced_value(
            name, entity_type, 'migration_speed_um_per_min',
        )
        if pv is not None:
            self.lineage_patrol_speed[lineage] = float(pv.value)
            logger.info("%s patrols at %.3g um/min from the library (%s, %s)",
                        lineage, pv.value, name, note)
        return f"{name}: {note}"

    def _patrol(self, immune_cell: ImmuneCell, dt: float):
        """Random patrol movement, ECM-attenuated."""
        # Random walk, biased up the chemokine gradient where there is
        # one. A biased random walk IS chemotaxis as leukocytes do it:
        # the cell keeps its own motility and tilts it, which is why the
        # bias mixes directions and leaves the speed alone.
        direction = np.random.randn(3)
        direction = direction / (np.linalg.norm(direction) + 1e-6)
        field = self._chemotaxis_gradient_field()
        if field is not None:
            gradient = np.asarray(field.get_gradient_at(immune_cell.position),
                                  dtype=float)
            magnitude = float(np.linalg.norm(gradient))
            if magnitude > 0.0:
                w = self.chemotaxis_bias
                direction = (1.0 - w) * direction + w * (gradient / magnitude)
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                self.chemotaxis_steps += 1

        # ECM barrier (Upgrade 6): patrol speed scales down with the
        # local stromal density. A T cell wandering into a fibrotic
        # region effectively stalls.
        base_speed = self._patrol_speed_for(immune_cell.cell_type)
        effective_speed = base_speed
        if self.cellular_module is not None:
            local_ecm = self.cellular_module.ecm_density_at(
                immune_cell.position
            )
            effective_speed = motility_attenuation(base_speed, local_ecm)
        immune_cell.velocity = direction * effective_speed

        # patrol_speed is um/MIN and dt is HOURS, so the conversion is x60.
        # This read `* dt * 0.01`, which is 6,000x too slow: at the default
        # 5 um/min and dt=0.05 h a cell stepped 0.0025 um instead of 15 um,
        # and over a 6 h run the whole immune compartment moved a median of
        # 0.022 um -- frozen. Nothing ever reached a tumour: the nearest
        # NK-to-cancer gap stayed at 12.7 um against a 10 um detection
        # radius, so recognition (which works) was never even attempted.
        step = immune_cell.velocity * dt * MINUTES_PER_HOUR

        # Do not let a cell cross more than its own sensing radius in one
        # step. Detection is evaluated once per step, so a displacement
        # larger than detection_radius lets a cell step clean over a target
        # it should have found -- at dt=0.05 h the uncapped step is 15 um
        # against a 10 um radius, which measurably broke the closed-loop
        # trace (the T cell overshot the cancer cell it was meant to kill).
        # This is a discretisation guard, not a speed limit: shorten dt and
        # the cap stops binding.
        reach = float(getattr(immune_cell, 'detection_radius', 0.0) or 0.0)
        if reach > 0.0:
            length = float(np.linalg.norm(step))
            if length > reach:
                step = step * (reach / length)
        immune_cell.position += step
    
    def _recognize(self, immune_cell: ImmuneCell, cancer_cell):
        """Decide whether this immune cell recognizes this cancer cell.

        Returns (recognized: bool, tcr_match: Optional[TCRMatch]).
        TCRMatch is populated only for T-cell recognitions; NK and
        macrophage paths keep the legacy threshold heuristic.
        """
        if immune_cell.cell_type == 'T_cell':
            # Upgrade 2: TCR-pMHC matching. The cancer cell must have at
            # least one MHC-I-displayed neoantigen, AND a clone in the
            # patient TCR repertoire must clear the recognition
            # threshold against one of those presentations.
            presentations: List[MHCPresentation] = getattr(
                cancer_cell, 'mhc1_displayed_peptides', []
            )
            if not immune_cell.tumour_reactive:
                return False, None            # a bystander sees nothing
            if not presentations or self._tcr_repertoire is None:
                return False, None
            # MHC-I downregulation gates display visibility too: a
            # cancer cell with mhc1_expression near 0 hides its
            # neoantigens. We require the displayed pool to be non-
            # empty *and* the surface expression to be above a small
            # epsilon -- the patent claim is the closed loop, not the
            # surface gate, so the threshold is intentionally lenient.
            # mhc1_surface, so hypoxic suppression counts toward
            # hiding the neoantigen pool. NOTE THE GATE IS LENIENT BY
            # DESIGN (0.05, and the comment above says why), and the
            # measured hypoxic floor is 0.373 of the normoxic level, so
            # hypoxia ALONE cannot push a cell under it: a cancer cell
            # at the 0.3 clonal baseline bottoms out at 0.112. Hypoxia
            # therefore does not silence T-cell recognition through this
            # path, and saying so is better than implying it does.
            # Estephan's effect on CD8 visibility is graded -- unique
            # presented peptides 2521 -> 184 -- and this gate cannot
            # express that. The graded term is mhc_level in
            # _target_kill_probability, which reads the same surface
            # level and multiplies the recognition signal by it; that
            # is the path hypoxia acts on for a T cell. This gate only
            # catches a cell that is dark for some OTHER reason, which
            # is what it was written for.
            if _mhc1_surface_of(cancer_cell) < 0.05:
                return False, None
            for pres in presentations:
                match = self._tcr_repertoire.best_match(pres)
                if match is not None and match.is_recognized:
                    return True, match
            return False, None

        elif immune_cell.cell_type == 'NK_cell':
            # Activating / inhibitory receptor balance. With the
            # patient's class-I typing on record, engagement is decided
            # by whether any subset of their NK compartment integrates a
            # net activating signal -- KIR-HLA licensing (Kim 2005,
            # Anfossi 2006) over missing self (Karre 1986). Without a
            # typing, the legacy step rule applies, but its threshold is
            # at least visible in config now instead of being a bare
            # 0.4 literal here. Measured, the old rule was a hard step:
            # identical kills at MHC-I 0.00 / 0.20 / 0.39 and none at
            # 0.40 / 0.41 / 0.80 / 1.00.
            if self._nk_licensing is not None:
                return self._nk_decision(
                    immune_cell, cancer_cell,
                ).recognized, None
            if self.nk_graded_missing_self:
                return self._nk_untyped_decision(cancer_cell).recognized, None
            return missing_self_recognized(
                _mhc1_surface_of(cancer_cell),
                self.nk_missing_self_threshold,
            ), None

        elif immune_cell.cell_type == 'macrophage':
            # Macrophage targeting is not antigen-restricted, so there
            # is no MHC gate to apply here -- but `return True` ignored
            # the don't-eat-me side entirely, and macrophage-only runs
            # measured identical kills at target MHC-I 0.0, 0.4 and 1.0.
            # Engagement now requires the PD-1 gate to leave some
            # phagocytic capacity; at PD-L1 = 0 that is the configured
            # baseline, so an untouched cell behaves exactly as before.
            # An M2 macrophage is pro-tumour, not tumoricidal, and
            # stops recognizing targets at all past the configured
            # polarization. The default cutoff is on the far side of
            # M0, so an unpolarized macrophage still recognizes
            # everything exactly as `return True` did.
            if (getattr(immune_cell, 'polarization', 0.0)
                    > self.macrophage_recognition_max_polarization):
                return False, None
            return self._macrophage_kill_probability(
                cancer_cell, immune_cell,
            ) > 0.0, None

        return False, None

    def _live_is_exhausted(self, match) -> bool:
        """Resolve a TCR clone's exhaustion state from the repertoire.

        ``TCRMatch`` is a *snapshot* taken at recognition time and cached
        on the immune cell as ``active_tcr_match``. It is rewritten only
        when the T cell re-recognizes a target, and cleared on target
        loss or kill. But exhaustion accrues on the clone, once per
        contact by any of its cells (``_register_tcr_engagement``), so the
        clone can cross the threshold while this cell's snapshot still
        reports PRECURSOR.

        Reading ``match.is_exhausted`` would miss that transition, which
        is precisely the chronic-antigen-exposure regime the two-state
        model exists to represent. Resolving against the repertoire by
        clone id keeps the ICB-rescue gate honest.

        Falls back to the snapshot when the clone is unknown to the
        repertoire (repertoire replaced mid-run, or a match constructed
        by a caller outside the normal recognition path).
        """
        if self._tcr_repertoire is None:
            return bool(match.is_exhausted)
        tcr = getattr(match, 'tcr', None)
        tcr_id = getattr(tcr, 'tcr_id', None)
        if tcr_id is None:
            return bool(match.is_exhausted)
        try:
            return (
                self._tcr_repertoire.exhaustion_state(tcr_id)
                is ExhaustionState.EXHAUSTED
            )
        except KeyError:
            return bool(match.is_exhausted)

    def _target_kill_probability(self, immune_cell: ImmuneCell, target_cell) -> float:
        """Per-encounter kill probability, per lineage.

        T cells with an active TCR match use the affinity * MHC * costim
        Hill rule from tcell_kill.kill_probability, then the sympathetic
        gate. NK cells use the KIR-HLA activating/inhibitory balance
        when the patient's class-I typing is on record and their own
        flat baseline otherwise. Macrophages use the PD-1-gated
        phagocytic probability. The three used to be one number.

        The final `return self.kill_probability` is now reachable only
        for an immune cell of an unrecognized type; it is not a T-cell
        fallback. See the comment on self.kill_probability in __init__.
        """
        if (immune_cell.cell_type == 'T_cell'
                and immune_cell.active_tcr_match is not None):
            match = immune_cell.active_tcr_match
            outcome = kill_outcome(
                affinity=match.affinity,
                # tcell_kill's own docstring defines mhc_level as the
                # "fraction of MHC-I surface coverage", and it enters
                # multiplicatively: signal = affinity * mhc_level *
                # costim * occupancy. So this is where hypoxia bites
                # for a T cell -- GRADED, not the lenient 0.05 display
                # gate in _recognize. At the measured floor (0.373) a
                # cognate pair's signal falls to 37% of its normoxic
                # value, which is the shape of Estephan's result: fewer
                # presented peptides, weaker recognition, not a cell
                # that vanishes. mhc1_expression was only ever the best
                # available proxy for coverage; it is the clonal level.
                mhc_level=_mhc1_surface_of(target_cell),
                costimulation=self.costimulation,
                checkpoint_block=self.checkpoint_block,
                # Lecture slide 52: exhausted clones cannot be rescued
                # by checkpoint blockade. The exhaustion state is read
                # LIVE from the repertoire rather than from the cached
                # TCRMatch -- see _live_is_exhausted for why.
                is_exhausted=self._live_is_exhausted(match),
                # How much of this cell's class I carries the peptide
                # this clone is specific for, from its predicted
                # affinity. Without it a cognate pair killed the same
                # whether the peptide bound at 12 nM or 12,000, so
                # predicted binding contributed nothing to the outcome
                # of choosing a target. 1.0 when the presentation
                # carries no IC50, which is the pre-existing behaviour.
                peptide_occupancy=(
                    occupancy_from_ic50(
                        getattr(match.presentation, 'ic50_nm', None))
                    if self.peptide_occupancy_enabled else 1.0),
            )
            # Sympathetic suppression (Upgrade 7): β2AR drive scales
            # T-cell function down; β-blocker rescues. Composes with
            # the affinity / MHC / costim / exhaustion axes as a
            # final multiplicative gate -- the cleanest place to add
            # it because every other knob has already resolved.
            sympathetic_mult = sympathetic_attenuation(
                self.stress_level,
                self.beta_blocker,
                max_suppression=self.sympathetic_max_suppression,
            )
            # Arginase-mediated M2 suppression: local M2 macrophages
            # express arginase-1 and deplete extracellular L-arginine,
            # downregulating CD3-zeta and blocking T-cell function
            # (Rodriguez PC et al., Cancer Res 2004;64:5839-49; Bronte V
            # & Zanovello P, Nat Rev Immunol 2005;5:641-54). A third
            # multiplicative gate alongside exhaustion and the
            # sympathetic axis. Exactly 1.0 when no M2 macrophage is
            # within the sampling radius, so a configuration with no
            # macrophages -- which is every immune configuration in the
            # test suite, including the flagship closed loop -- is a
            # provable no-op on the T-cell path.
            arginase_mult = arginase_attenuation(
                self._local_m2_burden(immune_cell.position),
                max_suppression=self.arginase_max_suppression,
            )
            lactate_mult = self._lactate_attenuation_at(immune_cell)
            # Treg suppression of the cytolytic machinery. A DIFFERENT
            # mechanism from the three above it, not a fourth copy of
            # one: TGF-beta represses perforin and granzyme expression
            # (Thomas & Massague 2005), and perforin hits are what this
            # engine's T-cell kill path actually counts, so this scales
            # the hit rate rather than recognition -- which is what
            # Chen 2005 measured being left intact. Exactly 1.0 with no
            # Treg fraction configured, which is every preset.
            treg_mult = self._treg_cytolytic_attenuation()
            return (
                outcome.kill_probability * sympathetic_mult * arginase_mult
                * lactate_mult * treg_mult
            )

        if immune_cell.cell_type == 'NK_cell':
            return (self._nk_kill_probability(immune_cell, target_cell)
                    * self._lactate_attenuation_at(immune_cell))
        if immune_cell.cell_type == 'macrophage':
            return self._macrophage_kill_probability(
                target_cell, immune_cell,
            )
        return self.kill_probability

    def _treg_cytolytic_attenuation(self) -> float:
        """Cytolytic capacity a T-cell contact retains at this Treg load.

        Exactly 1.0 when ``treg_fraction`` is None (unmeasured, the
        default) or 0.0, so every preset and every test that does not
        name a Treg fraction is a provable no-op.

        Compartment-grained on purpose. ``treg_fraction`` is a fraction
        of the T-cell compartment -- what a deconvolution reports -- and
        a population fraction constrains the compartment mean, not any
        one cell's neighbourhood. There is no Treg agent in this
        simulation to read a local density off, and inventing one would
        need a spatial Treg density that nothing here measures. Same
        reasoning as ``initial_polarization``'s docstring.
        """
        if not self.treg_fraction:
            return 1.0
        return treg_cytolytic_attenuation(
            self.treg_fraction,
            max_loss=self.treg_max_cytolytic_loss,
            ratio_full=self.treg_ratio_full_suppression,
        )

    def _lactate_attenuation_at(self, immune_cell: ImmuneCell) -> float:
        """Kill function retained at the effector's interstitial lactate;
        exactly 1.0 without a lactate field or at normal tissue levels."""
        fields = getattr(self.spatial_module, 'fields', None) or {}
        field = fields.get('lactate')
        if field is None or self.lactate_max_suppression <= 0.0:
            return 1.0
        return lactate_attenuation(field.get_concentration_at(immune_cell.position),
                                   max_suppression=self.lactate_max_suppression)

    def _kill_target(self, immune_cell: ImmuneCell, target_cell):
        """Kill target cancer cell.

        Always emits CANCER_KILLED (backwards-compat with everything
        subscribed to it). T-cell kills additionally emit
        CELL_KILLED_BY_TCELL so the closed-loop event trace
        MUTATION_OCCURRED -> PEPTIDE_GENERATED -> PEPTIDE_PRESENTED ->
        CELL_KILLED_BY_TCELL is recoverable from the event log.
        """
        # What the kill was done WITH. The library holds the effectors
        # now -- perforin, the granzymes, FasL, Fas, TRAIL, wired to the
        # caspases that were already there -- and until this, nothing in
        # the simulation referred to any of them: a kill was a counter.
        route = self._kill_route(immune_cell)
        released = 0
        reserve = getattr(immune_cell, 'lytic_granules', None)
        if route == 'granule_exocytosis' and reserve:
            low, high = self.GRANULES_PER_KILL
            # Its OWN stream. Drawing from the global numpy RNG would
            # consume numbers the rest of the simulation was going to
            # use, so every draw after the first kill shifts and the
            # whole trajectory moves -- measured here as a pinned
            # engagement count going from 6 to 2 and a hypoxic death
            # count from 60 to 58, with nothing about hypoxia changed.
            # An addition that is meant to record what happened must not
            # alter what happens.
            released = int(self._granule_rng.integers(low, high + 1))
            released = min(released, int(reserve))
            immune_cell.lytic_granules = max(0.0, reserve - released)

        self.emit_event(EventTypes.CANCER_KILLED, {
            'cell_id': target_cell.cell_id,
            'killer_id': immune_cell.cell_id,
            'killer_type': immune_cell.cell_type,
            'position': target_cell.position.tolist(),
            'route': route,
            'granules_released': released,
            'granules_remaining': getattr(immune_cell, 'lytic_granules', None),
        })
        self.total_kills += 1
        self.total_granules_released += released

        if (immune_cell.cell_type == 'T_cell'
                and immune_cell.active_tcr_match is not None):
            match = immune_cell.active_tcr_match
            self.total_tcell_kills += 1
            self.emit_event(EventTypes.CELL_KILLED_BY_TCELL, {
                'cell_id': target_cell.cell_id,
                'killer_id': immune_cell.cell_id,
                'tcr_id': match.tcr.tcr_id,
                'peptide': match.presentation.peptide.sequence,
                'hla_allele': match.presentation.hla_allele,
                'mutation': match.presentation.peptide.mutation_label,
                'source_gene': match.presentation.peptide.source_gene,
                'affinity': match.affinity,
                'position': target_cell.position.tolist(),
            })

        # An NK cell that has made its last kill is spent.
        if immune_cell.serial_kill_capacity is not None:
            immune_cell.serial_kills += 1
            if immune_cell.serial_kills >= immune_cell.serial_kill_capacity:
                immune_cell.spent_until = self.clock_h + self.nk_recovery_hours
                self.total_nk_spent += 1

        # Deactivate immune cell
        self._release(immune_cell)

    def _draw_nk_capacity(self) -> int:
        return draw_serial_kill_capacity(
            self._nk_capacity_rng.poisson, self.nk_serial_kills_mean)

    def _is_spent(self, immune_cell: ImmuneCell) -> bool:
        """Whether this cell has killed its fill and not yet recovered.

        A spent cell keeps moving and is never engaged, which is what
        Bhat & Watzl saw: the cells survive, depleted of perforin and
        granzyme B. Recovery makes it a fresh cell with a new capacity.
        """
        until = immune_cell.spent_until
        if until is None:
            return False
        if self.clock_h < until:
            return True
        immune_cell.spent_until = None
        immune_cell.serial_kills = 0
        immune_cell.serial_kill_capacity = self._draw_nk_capacity()
        return False

    # ---- Macrophage M1/M2 polarization -------------------------

    def _immune_neighbours(self, position, exclude_id=None):
        """Immune cells in tissue within the cytokine radius.

        On-demand neighbour sampling, following the precedent of
        spatial/ecm_barrier.ecm_density_at. O(n) per call, which is what
        the recognition loop around it already costs.
        """
        out = []
        r2 = self.cytokine_sampling_radius * self.cytokine_sampling_radius
        for cell in self.immune_cells.values():
            if cell.in_blood or cell.cell_id == exclude_id:
                continue
            d = cell.position - position
            if float(np.dot(d, d)) <= r2:
                out.append(cell)
        return out

    def _local_ifn_gamma(self, position, exclude_id=None,
                         neighbours=None) -> float:
        """Local IFN-gamma at a position, in [0, 1].

        Prefers the solved ``ifn_gamma`` field when a spatial module is
        attached, and falls back to counting activated T cells within
        the 30 um paracrine radius when one is not.

        The fallback is what this method used to be, and it was honest
        about itself: no field, no diffusion solver, and none claimed.
        It is still the right answer with no spatial module, and every
        test that exercises it unattached gets exactly the old numbers.
        But once the field exists, keeping two representations of the
        same cytokine means they can disagree -- so the field wins where
        there is one, and the conversion is the SAME calibration the
        MHC-I response uses (IFN_GAMMA_PROXY_SATURATION: the level three
        activated effectors at contact produce, three within 30 um being
        this proxy's own saturation point). The two therefore agree
        where the proxy is defined.

        Two things change when the field is used, and both are the
        field being more right: the signal falls off with distance
        rather than counting a 30 um ball, and NK cells contribute,
        which the count never did -- Brand et al. 2016 (PMID 27641098)
        read both T and NK arms by their IFN-gamma output.

        ``neighbours`` lets a caller that already has the neighbour list
        reuse it instead of rescanning; it is only used by the fallback.
        """
        field = (getattr(self.spatial_module, 'fields', None) or {}).get('ifn_gamma')
        if field is not None:
            from cognisom.modules.cellular_module import IFN_GAMMA_PROXY_SATURATION
            level = float(field.get_concentration_at(position))
            return min(1.0, max(0.0, level / IFN_GAMMA_PROXY_SATURATION))
        if neighbours is None:
            neighbours = self._immune_neighbours(position, exclude_id)
        n = sum(
            1 for c in neighbours
            if c.cell_type == 'T_cell' and c.activated
        )
        return local_signal(
            n, saturation_count=self.cytokine_saturation_count)

    def _local_m2_secretion(self, position, species, exclude_id=None,
                            neighbours=None) -> float:
        """Local level of one M2 species from nearby macrophages.

        Each neighbour contributes its own ``cytokine_output``, so the
        signal is graded by how M2 each macrophage actually is rather
        than by a label. Exactly 0.0 with no macrophage nearby.
        """
        if neighbours is None:
            neighbours = self._immune_neighbours(position, exclude_id)
        total = 0.0
        for c in neighbours:
            if c.cell_type != 'macrophage':
                continue
            total += cytokine_output(
                getattr(c, 'polarization', 0.0))[species]
        return local_signal(
            total, saturation_count=self.cytokine_saturation_count)

    def _local_m2_burden(self, position, exclude_id=None) -> float:
        """Local arginase-1 burden from M2 macrophages, in [0, 1].

        Exactly 0.0 when no macrophage is nearby, which is what makes
        the arginase gate on the T-cell path a provable no-op in any
        configuration with no macrophages -- including the flagship
        closed loop, which configures none.
        """
        return self._local_m2_secretion(position, 'ARG1', exclude_id)

    def _local_hypoxia(self, position) -> float:
        """Hypoxia drive at a position, from the nearest living cell.

        Returns 0.0 with no cellular module linked and 0.0 when no cell
        is in range: absent oxygen data is not hypoxia. Hypoxia and
        tumour-derived lactate push tumour-associated macrophages toward
        M2 (Colegio OR et al., Nature 2014;513:559-63; Henze AT &
        Mazzone M, J Clin Invest 2016;126:3672-9). Note this needs a
        VascularModule in the run to read a graded field -- without one
        the tissue dies off and oxygen stops being informative.
        """
        if self.cellular_module is None:
            return 0.0
        cells = self.cellular_module.cells
        radius = self.cytokine_sampling_radius
        # THIS is the engine's quadratic term, not the target scan: one
        # pass over every living cell per macrophage per step, measured
        # at 3.9 s of the immune module's 4.8 s on a 6,120-cell slab.
        # The index bounds it to the ~25 cells a 30 um sphere holds at
        # this packing, whatever the population.
        index = getattr(self, '_cell_index', None)
        candidates = (cells.values() if index is None else
                      (cells[cid] for cid in index.candidates_within(
                          position, radius) if cid in cells))
        best = None
        best_d2 = radius ** 2
        for cell in candidates:
            if not cell.alive:
                continue
            d = cell.position - position
            d2 = float(np.dot(d, d))
            # `<=`, so among equidistant cells the LAST in dict order
            # wins. The index preserves that order precisely so this
            # comparison keeps choosing what it always chose.
            if d2 <= best_d2:
                best_d2 = d2
                best = cell
        if best is None:
            return 0.0
        return hypoxia_signal(getattr(best, 'oxygen', NORMOXIC_OXYGEN))

    def _update_polarization(self, immune_cell: ImmuneCell, dt: float):
        """One polarization relaxation step for one macrophage."""
        pos = immune_cell.position
        own = immune_cell.cell_id
        # One neighbour scan feeds both cytokine arms. The recognition
        # loop around this already pays two O(n) ecm_density_at scans
        # per immune cell per step, so the added cost is bounded by that
        # precedent rather than new in kind -- but there is no reason to
        # pay it three times over. Measured: merging the scans cut the
        # overhead at 8 macrophages from 1.34x to 1.20x, with
        # byte-identical polarization values.
        neighbours = self._immune_neighbours(pos, own)
        m2_signal = self._local_m2_secretion(
            pos, 'IL10', own, neighbours)
        target = polarization_target(
            ifn_gamma=self._local_ifn_gamma(pos, own, neighbours),
            # One IL-10 / TGF-beta term, not two: the simulated M2
            # source secretes both and they act on the same arm, so
            # splitting them would double-count one signal.
            il10=m2_signal,
            tgf_beta=0.0,
            hypoxia=self._local_hypoxia(pos),
        )
        immune_cell.polarization = polarization_step(
            immune_cell.polarization,
            target,
            dt,
            tau_hours=self.polarization_tau_hours,
        )

    def get_innate_state(self) -> Dict[str, Any]:
        """Innate-arm readout: NK licensing, macrophage polarization, and
        the provenance of each.

        Both halves report provenance separately because they are
        measured to different degrees. The NK ligand side is real
        patient data (OptiType class-I typing from read data); the KIR
        side is a population carrier-frequency prior, and
        ``nk_kir_patient_specific`` says so. The macrophage seed is
        'unmeasured' unless a caller both supplied an M2 fraction and
        declared it measured -- and no patient in this platform has a
        measured M1/M2 ratio today, so 'unmeasured' is the correct
        answer and the default.

        """
        macrophages = [
            c for c in self.immune_cells.values()
            if c.cell_type == 'macrophage' and not c.in_blood
        ]
        pols = [c.polarization for c in macrophages]
        labels: Dict[str, int] = {}
        for c in macrophages:
            label = polarization_label(c.polarization)
            labels[label] = labels.get(label, 0) + 1

        if self.macrophage_polarization_mix:
            # A cohort's mix, e.g. TCGA PRAD -- never this patient's.
            source = 'population_prior'
        elif self.macrophage_m2_fraction is None:
            source = 'unmeasured'
        elif self.immune_profile_measured:
            source = 'patient_measured'
        else:
            source = 'configured_unmeasured'

        lic = self._nk_licensing
        return {
            # NK arm
            'nk_model': self._nk_model_name(),
            'nk_graded_ceiling': self.nk_graded_ceiling,
            'nk_kill_probability': self.nk_kill_probability,
            'macrophage_kill_probability': self.macrophage_kill_probability,
            'tcell_additive_cytotoxicity': self.tcell_additive_cytotoxicity,
            'total_perforin_hits': self.total_perforin_hits,
            'kill_calibration': calibration_report(),
            'macrophage_polarization_source': self.macrophage_polarization_source,
            'nk_missing_self_threshold': self.nk_missing_self_threshold,
            'nk_patient_specific': (
                lic.hla.is_patient_specific if lic is not None else False
            ),
            # The KIR half is a population carrier-frequency prior, not
            # a measurement: nothing in this platform types KIR.
            'nk_kir_patient_specific': (
                lic.kir.is_patient_specific if lic is not None else False
            ),
            'nk_licensed_fraction': (
                lic.licensed_fraction if lic is not None else None
            ),
            'nk_ligand_groups': (
                [g.value for g in lic.hla.groups] if lic is not None else None
            ),
            # Macrophage arm
            'macrophage_kill_probability': self.macrophage_kill_probability,
            'tumour_opsonisation': self.tumour_opsonisation,
            'cd47_block': self.cd47_block,
            'macrophage_licence': self.macrophage_licence(),
            'n_macrophages_in_tissue': len(macrophages),
            'mean_macrophage_polarization': (
                float(sum(pols) / len(pols)) if pols else None
            ),
            'macrophage_polarization_counts': labels,
            'macrophage_polarization_enabled':
                self.macrophage_polarization_enabled,
            'macrophage_m2_fraction': self.macrophage_m2_fraction,
            'macrophage_polarization_source': source,
            'macrophage_pd1_max_suppression':
                self.macrophage_pd1_max_suppression,
            'immune_profile_measured': self.immune_profile_measured,
        }

    def get_state(self) -> Dict[str, Any]:
        """Return current immune state"""
        active_immune = [ic for ic in self.immune_cells.values() if not ic.in_blood]
        activated_immune = [ic for ic in active_immune if ic.activated]
        
        t_cells = [ic for ic in active_immune if ic.cell_type == 'T_cell']
        nk_cells = [ic for ic in active_immune if ic.cell_type == 'NK_cell']
        macrophages = [ic for ic in active_immune if ic.cell_type == 'macrophage']
        
        return {
            'n_immune_cells': len(active_immune),
            'n_activated': len(activated_immune),
            'n_t_cells': len(t_cells),
            'n_nk_cells': len(nk_cells),
            'n_macrophages': len(macrophages),
            'total_kills': self.total_kills,
            'total_granules_released': self.total_granules_released,
            'nk_serial_kill_limit': self.nk_serial_kill_limit,
            'tcell_tumour_reactive_fraction': self.tcell_tumour_reactive_fraction,
            'n_tcells_tumour_reactive': sum(
                1 for c in self.immune_cells.values()
                if c.cell_type == 'T_cell' and c.tumour_reactive),
            'total_nk_spent': self.total_nk_spent,
            'n_nk_spent': sum(
                1 for c in self.immune_cells.values()
                if c.spent_until is not None and self.clock_h < c.spent_until),
            'lytic_reserves': {
                c.cell_id: getattr(c, 'lytic_granules', None)
                for c in self.immune_cells.values()
                if getattr(c, 'lytic_granules', None) is not None
            },
            'total_activations': self.total_activations,
            'total_recruited': self.total_recruited,
            # ── Adaptive suppression ───────────────────────────────
            # Both of these were producer-only keys until this change,
            # so the readout says the realised multiplier and the
            # realised clone count, not just the fraction that was
            # asked for. None means unmeasured; 1.0 / 0 means no effect.
            'treg_fraction': self.treg_fraction,
            'treg_cytolytic_retained': self._treg_cytolytic_attenuation(),
            'treg_calibration': treg_calibration_report(self.treg_fraction),
            't_cell_initial_exhaustion': self.t_cell_initial_exhaustion,
            'n_clones_exhausted': (
                self._tcr_repertoire.exhausted_count()
                if self._tcr_repertoire is not None else None
            ),
            'total_exhaustion_transitions': self.total_exhaustion_transitions,
            # Innate arm. nk_model names the rule that actually ran.
            # The HLA and KIR halves of patient-specificity are reported
            # separately because only the HLA half can be measured here:
            # the KIR half is a population carrier-frequency prior.
            'nk_model': (
                'kir_hla_balance' if self._nk_licensing is not None
                else 'missing_self_threshold'
            ),
            'nk_patient_specific': (
                self._nk_licensing.hla.is_patient_specific
                if self._nk_licensing is not None else False
            ),
            'nk_kir_patient_specific': (
                self._nk_licensing.kir.is_patient_specific
                if self._nk_licensing is not None else False
            ),
            'nk_licensed_fraction': (
                self._nk_licensing.licensed_fraction
                if self._nk_licensing is not None else None
            ),
            'nk_ligand_groups': (
                [g.value for g in self._nk_licensing.hla.groups]
                if self._nk_licensing is not None else None
            ),
            # Macrophage arm. None when there are no macrophages in
            # tissue -- absent, not zero, the shape twin_config now
            # uses. The full readout with provenance is
            # get_macrophage_state().
            # What licenses phagocytosis at all in this run: a
            # macrophage does not eat a CD47-intact, unmarked tumour
            # cell (Dooling 2023, PMID 37095318), so a run has to say
            # whether anything marked one.
            'tumour_opsonisation': self.tumour_opsonisation,
            'cd47_block': self.cd47_block,
            'macrophage_licence': self.macrophage_licence(),
            'mean_macrophage_polarization': (
                float(sum(getattr(ic, 'polarization', 0.0)
                          for ic in macrophages)
                      / len(macrophages)) if macrophages else None
            ),
            'macrophage_polarization_source': (
                'unmeasured' if self.macrophage_m2_fraction is None
                else ('patient_measured' if self.immune_profile_measured
                      else 'configured_unmeasured')
            ),
            # The legacy step rule's threshold, which used to be a bare
            # 0.4 literal inside _recognize and is now visible.
            'nk_missing_self_threshold': self.nk_missing_self_threshold,
            # Where each lineage's patrol speed came from: config, a cited
            # library value, or the reason the library had none to give.
            'patrol_speed_source': dict(self.patrol_speed_source),
            'contact_time_source': {k: dict(v) for k, v in
                                    self.contact_time_source.items()},
            # Reported whether or not it is enabled, so a run always
            # says whether its T cells could divide. An absent key would
            # read as "this build has no such mechanism".
            'tcell_expansion': expansion_report(
                self.tcell_expansion_enabled,
                cycle_h=self.tcell_division_hours,
                program_divisions=self.tcell_program_divisions,
                divided=self.total_tcell_divisions,
                founders=self.total_expansion_founders,
            ),
        }
    
    # Event handlers
    def on_cell_transformed(self, data):
        """Handle cell transformation - recruit more immune cells"""
        # Recruit additional immune cell
        position = data['position']
        
        # Add new T cell near transformation site
        offset = np.random.randn(3) * 20
        new_pos = np.array(position) + offset
        
        self.add_immune_cell(new_pos, 'T_cell')
        self.total_recruited += 1
        
        self.emit_event(EventTypes.IMMUNE_RECRUITED, {
            'cell_type': 'T_cell',
            'position': new_pos.tolist(),
            'reason': 'cell_transformation'
        })
    
    def on_cell_divided(self, data):
        """Handle cell division - track population"""
        # Could recruit more immune cells if cancer is dividing rapidly.
        # The 10% per division is unsourced. The recruit used to be an NK
        # cell every time, whatever the configured infiltrate -- it put NK
        # cells into a run configured with none, and pushed every run back
        # toward NK cells after the mix was set from prostate tumours. It
        # is now drawn from the configured mix, on its own stream.
        if data['cell_type'] == 'cancer':
            if np.random.random() < 0.1:  # 10% chance
                lineage = self._recruit_lineage()
                if lineage is None:
                    return
                position = data['position']
                offset = np.random.randn(3) * 20
                new_pos = np.array(position) + offset
                
                self.add_immune_cell(new_pos, lineage)
                self.total_recruited += 1

    def _recruit_lineage(self) -> Optional[str]:
        """A lineage drawn from the configured infiltrate, or None if empty."""
        weights = {'T_cell': self.n_t_cells, 'NK_cell': self.n_nk_cells,
                   'macrophage': self.n_macrophages}
        total = sum(weights.values())
        if total <= 0:
            return None
        names = list(weights)
        p = np.array([weights[k] for k in names], dtype=float) / total
        return names[int(self._recruit_rng.choice(len(names), p=p))]


# Test
if __name__ == '__main__':
    from cognisom.core import SimulationEngine, SimulationConfig
    from cellular_module import CellularModule
    
    print("=" * 70)
    print("Immune Module Test")
    print("=" * 70)
    print()
    
    # Create engine
    engine = SimulationEngine(SimulationConfig(dt=0.01, duration=1.0))
    
    # Register modules
    engine.register_module('cellular', CellularModule, {
        'n_normal_cells': 10,
        'n_cancer_cells': 5,
        'division_time_cancer': 10.0  # Slow for testing
    })
    
    engine.register_module('immune', ImmuneModule, {
        'n_t_cells': 5,
        'n_nk_cells': 3,
        'n_macrophages': 2
    })
    
    # Initialize
    engine.initialize()
    
    # Link modules
    immune = engine.modules['immune']
    cellular = engine.modules['cellular']
    immune.set_cellular_module(cellular)
    
    print("Modules linked")
    print()
    
    # Run simulation
    engine.run()
    
    # Get results
    print("\nImmune State:")
    immune_state = immune.get_state()
    for key, value in immune_state.items():
        print(f"  {key}: {value}")
    
    print("\nCellular State:")
    cellular_state = cellular.get_state()
    for key, value in cellular_state.items():
        print(f"  {key}: {value}")
    
    print()
    print("=" * 70)
    print("✓ Immune module working!")
    print("=" * 70)
