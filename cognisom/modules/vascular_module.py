#!/usr/bin/env python3
"""
Vascular Module
===============

Handles blood vessel network and nutrient/waste exchange.

Features:
- Capillary network
- O2 delivery
- Glucose delivery
- Waste removal (CO2, lactate)
- Diffusion-based exchange
- Distance-dependent gradients
"""

import sys
sys.path.insert(0, '..')

import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

from cognisom.core.module_base import SimulationModule
from cognisom.core.event_bus import EventTypes
# The level that actually kills a cell, imported rather than copied: the
# lethal-corner condition below is DERIVED from it, and a local copy went
# stale for 48 days when cellular_module retired 0.02 on 2026-10-26.
from cognisom.modules.cellular_module import ANOXIC_O2_LEVEL
# The scale and the two levels derived from it live in ONE place, so that
# an anchor and a vessel boundary can never again be the same literal.
from cognisom.modules.oxygen_scale import (
    ARTERIAL_O2_LEVEL, ARTERIAL_PO2_MMHG, CAPILLARY_O2_LEVEL,
    CAPILLARY_PO2_MMHG, HYPOXIC_O2_LEVEL, HYPOXIC_PO2_MMHG,
    MMHG_PER_O2_LEVEL, from_mmhg, to_mmhg)


# Largest geometry factor krogh_weight will return. The exchange step is
# clamped to the driving gradient, so this only has to be big enough that
# permeability * cap * dt >= 1 for every dt the engine runs; at 0.79 /h
# and dt = 1e-4 h that needs > 1.3e4.
_WEIGHT_CAP = 1.0e6


def krogh_shape(r: float, r_cap: float, r_tissue: float) -> float:
    """Krogh-cylinder concentration-drop shape function, in μm^2:

        shape(r) = Rt^2 * ln(r / Rc) - (r^2 - Rc^2) / 2

    Zero at r = Rc and monotonically increasing on [Rc, Rt] (its
    derivative Rt^2/r - r vanishes only at r = Rt).
    """
    return r_tissue * r_tissue * np.log(r / r_cap) - 0.5 * (r * r - r_cap * r_cap)


def krogh_weight(distance: float, r_cap: float, r_tissue: float) -> float:
    """shape(Rt) / shape(distance): the dimensionless conductance weight,
    exactly 1.0 at the lethal corner and rising towards the vessel."""
    if not (r_tissue > r_cap > 0.0):
        return 0.0
    if distance <= r_cap:
        return _WEIGHT_CAP
    denom = krogh_shape(distance, r_cap, r_tissue)
    if denom <= 0.0:
        return _WEIGHT_CAP
    return float(min(krogh_shape(r_tissue, r_cap, r_tissue) / denom,
                     _WEIGHT_CAP))


# ── how a cell gets its oxygen ──────────────────────────────────────────
#
# MEASURED 2026-12-08, section layout, ~2,100 cells, 3 seeds: under
# KROGH_NEAREST the per-cell oxygen distribution is BINARY. Converting
# with this module's own mapping (0.21 == arterial 100 mmHg):
#
#     pitch  vessels  worst um  median mmHg  HP10 %  anoxic %
#       22      35      17.8       70.60       0.0      0.0
#       60       5      48.4       29.18       0.0      0.0
#       90       4      55.1       23.24       1.1      1.1
#      120       3      72.1       19.11      19.5     19.5
#      180       2     129.6        0.00      66.4     66.4
#
# HP10 and the anoxic fraction are EQUAL at every pitch: at pitch 120 the
# 0.071-10 mmHg band holds 1 cell of 2,077, and at pitch 180, 0 of 1,875.
# A cell is comfortable or it is dead, with nothing in between, because
# `_exchange_with_tissue` serves each cell from its NEAREST capillary only
# and gives it nothing at all past `exchange_radius`. Supply from the
# other vessels never superposes, so there is no partial-supply regime --
# and the 22 um default pitch was chosen so that no cell falls outside the
# cylinder, which is what keeps every shipped preset well perfused.
#
# That makes measured human prostate tumour oxygenation UNREACHABLE.
# Milosevic 2012 (PMID 22465832), n=247 localized prostate cancers,
# electrode: median pO2 6.8 mmHg and median HP10 63%. Pitch 180 reaches
# HP10 66.4% but with a median of 0.00 -- the right fraction by the wrong
# mechanism, those cells anoxic and dying rather than hypoxic and alive.
# No pitch matches both numbers.
#
# Removing the cutoff is not an option: krogh_shape is only valid on
# [Rc, Rt]. Its derivative Rt^2/r - r changes sign at Rt, so past the
# lethal corner the shape function FALLS and krogh_weight -- a ratio with
# it underneath -- would start RISING again with distance. The cutoff is
# load-bearing for that kernel.
#
#: Each cell is served by its nearest capillary through the Krogh
#: cylinder, and receives nothing beyond ``exchange_radius``. The
#: shipped behaviour; every pinned number in the suite assumes it.
OXYGEN_KROGH_NEAREST = "krogh_nearest"
#: PROTOTYPE. Per-cell oxygen is read from the spatial module's oxygen
#: diffusion field, which already has every capillary as a Dirichlet
#: boundary at blood level and every cell as an uptake sink, and is
#: already solved every step -- and read by nothing (the signal
#: inventory lists it as one of the three dead fields). Diffusion has no
#: cutoff, so this is the mode that can populate the 1-10 mmHg band.
#:
#: Needs ``set_spatial_module``. The field is solved by the spatial
#: module, which EngineRunner registers AFTER this one, so the values
#: read here are one step old. The oxygen field is solved implicitly to
#: its steady state rather than time-stepped, so that lag is the
#: previous step's sources and sinks, not a transient.
OXYGEN_FROM_FIELD = "field"

OXYGEN_SUPPLY_MODES = (OXYGEN_KROGH_NEAREST, OXYGEN_FROM_FIELD)


#: Serum total testosterone of a eugonadal man, nM, and the free fraction
#: (Vermeulen 1999, PMID 10523012). Population midpoints -- ESTIMATE.
EUGONADAL_TOTAL_TESTOSTERONE_NM = 17.0
FREE_TESTOSTERONE_FRACTION = 0.02
#: The free level the capillary wall is held at in a eugonadal man, nM.
#: Tissue DHT is referenced to THIS supply (see CellularModule).
EUGONADAL_FREE_TESTOSTERONE_NM = EUGONADAL_TOTAL_TESTOSTERONE_NM * FREE_TESTOSTERONE_FRACTION


@dataclass
class Capillary:
    """Blood capillary"""
    capillary_id: int
    start: np.ndarray
    end: np.ndarray
    
    # Blood contents. A CAPILLARY, not an artery -- see CAPILLARY_O2_LEVEL.
    oxygen: float = CAPILLARY_O2_LEVEL  # 40 mmHg (Tsai 2003, PMID 12843412)
    glucose: float = 5.0  # mM
    testosterone: float = 0.0  # nM, FREE (unbound) plasma testosterone
    
    # Flow
    flow_rate: float = 0.5  # mm/s
    diameter: float = 8.0  # μm
    
    # Exchange parameters.
    #
    # exchange_radius is the KROGH RADIUS: the radial distance at
    # which the most demanding cell type in the model reaches its own
    # death threshold at steady state (the classical lethal corner).
    # The inner boundary of that cylinder is the vessel wall, at
    # radius_um = diameter / 2, exposed as a property so that
    # `diameter` stays the single source of truth.
    #
    # The permeabilities are LUMPED CONDUCTANCES in 1/hour, not
    # diffusivities. Each is fixed outright, with no free parameter,
    # by the lethal-corner condition
    #     permeability = q_max / (C_arterial - C_death)
    # evaluated on this model's own numbers:
    #   O2       max(0.15, 0.10) / (0.0840 - 0.00015) = 1.789 /h
    #   glucose  max(0.20, 0.50) / (5.00 - 0.50) = 0.111 /h
    #   lactate  0.10 /h / 1.5 mM / weight(11.7um) = 0.034 /h
    # See VascularModule._exchange_with_tissue for the derivation.
    # NOTE: VascularModule.exchange_rate multiplies the conductance,
    # so it shrinks the effective lethal corner: the Krogh profile is
    # flat at r = Rt by construction, which makes that dial far more
    # sensitive near 1.0 than it looks (1.0 -> 50 um, 0.9 -> ~29 um,
    # 0.4 -> ~9 um).
    exchange_radius: float = 50.0            # μm (Krogh radius)
    #: DERIVED, no free parameter: q_max / (C_capillary - C_death). Both
    #: inputs were stale until 2026-12-13 -- it read 0.15/(0.21 - 0.02),
    #: an ARTERIAL wall and a death threshold cellular_module retired on
    #: 2026-10-26 (commit 02c2b6e) in favour of ANOXIC_O2_LEVEL, 134x
    #: lower. Both are now imported or named, so neither can go stale
    #: again without this line changing with it.
    permeability_O2: float = 0.15 / (CAPILLARY_O2_LEVEL - ANOXIC_O2_LEVEL)
    permeability_glucose: float = 0.1111111  # 1/h = 0.50 / 4.50
    permeability_lactate: float = 0.0344828  # 1/h, MCT efflux
    
    def __post_init__(self):
        self.length = np.linalg.norm(self.end - self.start)

    @property
    def radius_um(self) -> float:
        """Vessel radius in μm: the inner boundary of the Krogh
        cylinder. Derived from ``diameter`` so the two cannot drift.
        """
        return 0.5 * self.diameter
    
    def get_position(self, t: float) -> np.ndarray:
        """Get position along capillary (t: 0-1)"""
        return self.start + t * (self.end - self.start)

    def distance_to(self, position: np.ndarray) -> float:
        """Perpendicular distance from ``position`` to this capillary,
        treated as a line SEGMENT (the projection is clamped to the
        endpoints). This is the radial coordinate of the Krogh cylinder,
        not the distance to an arbitrary sample point.
        """
        along = self.end - self.start
        along_sq = float(np.dot(along, along))
        if along_sq <= 0.0:
            return float(np.linalg.norm(position - self.start))
        s = float(np.dot(position - self.start, along) / along_sq)
        s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
        return float(np.linalg.norm(position - (self.start + s * along)))

    def conductance_weight(self, distance: float) -> float:
        """Dimensionless Krogh geometry factor at radius ``distance``.

        The Krogh-cylinder steady state for uniform consumption M and
        Krogh diffusion coefficient K, with a no-flux boundary at the
        tissue radius Rt, is

            dP(r) = (M / 2K) * [ Rt^2 ln(r/Rc) - (r^2 - Rc^2)/2 ]
                  = (M / 2K) * shape(r)

        The prefactor M/2K cancels when that profile is normalised by
        its own value at the lethal corner, so shape(Rt)/shape(r) is a
        pure function of the geometry (Rc, Rt) and is therefore the same
        for every zeroth-order species. That is why one weight serves
        O2, glucose and lactate alike.

        Returns shape(Rt)/shape(r): exactly 1.0 at r = Rt, growing
        without bound as r approaches the vessel wall. Capped at
        _WEIGHT_CAP, which is harmless because the exchange step is
        clamped to the driving gradient -- any sufficiently large value
        gives the same correct answer of "equilibrates within a step".
        """
        return krogh_weight(distance, self.radius_um, self.exchange_radius)


class VascularModule(SimulationModule):
    """
    Vascular system simulation module
    
    Manages:
    - Capillary network
    - O2/glucose delivery
    - Waste removal
    - Diffusion-based exchange
    - Hypoxia detection
    
    Events Emitted:
    - HYPOXIA_DETECTED: When tissue becomes hypoxic
    - VESSEL_FORMED: When angiogenesis occurs
    
    Events Subscribed:
    - CELL_DIVIDED: Track nutrient demand
    - CELL_DIED: Reduce demand
    """
    
    def __init__(self, config: Dict = None):
        super().__init__(config)
        
        # Capillary network
        self.capillaries: Dict[int, Capillary] = {}
        self.next_capillary_id = 0
        
        # Parameters. Read self.config, not the raw argument:
        # SimulationModule.__init__ normalises None to {}, so reading
        # `config` directly made VascularModule() raise
        # AttributeError: 'NoneType' object has no attribute 'get'.
        self.n_capillaries = self.config.get('n_capillaries', 8)
        # The ANCHOR (what 'arterial' means on this scale) and the
        # BOUNDARY (what a capillary actually carries) are separate keys.
        # Lowering arterial_O2 to model a hypoxic vessel is the mistake
        # this split exists to prevent: it rescales SpatialModule's
        # uptake normaliser and the render ramps as a side effect.
        self.arterial_O2 = self.config.get('arterial_O2', ARTERIAL_O2_LEVEL)
        self.capillary_O2 = self.config.get('capillary_O2', CAPILLARY_O2_LEVEL)
        self.arterial_glucose = self.config.get('arterial_glucose', 5.0)
        # Free plasma testosterone, the level the capillary wall is held
        # at for the testosterone field: only the unbound steroid crosses
        # it. Total testosterone in eugonadal men is ~10-35 nM and about
        # 2% of it is free (Vermeulen 1999, PMID 10523012, the standard
        # calculated-free-T method). 17 nM x 0.02 = 0.34 nM. Both are
        # population midpoints, not a measurement of this patient:
        # ESTIMATE. Medical castration takes serum T to ~6% of baseline
        # (Page 2006, PMID 16882745: -94%); a preset models androgen
        # deprivation by setting serum_total_testosterone_nM to that.
        self.serum_total_testosterone_nM = float(
            self.config.get('serum_total_testosterone_nM', EUGONADAL_TOTAL_TESTOSTERONE_NM))
        self.free_testosterone_fraction = float(
            self.config.get('free_testosterone_fraction', FREE_TESTOSTERONE_FRACTION))
        # Arterial lactate and tissue perfusion, for the lactate field's
        # budget (see SpatialModule._lactate_vessel_level). Resting
        # arterial lactate is 0.5-1.5 mM; 1.0 is the midpoint: ESTIMATE.
        # Prostate perfusion is measured at 0.07-0.55 mL/mL/min (PMID
        # 30510847); 0.15 is a low-normal value: ESTIMATE.
        self.blood_lactate_mM = float(self.config.get('blood_lactate_mM', 1.0))
        self.perfusion_ml_per_ml_min = float(self.config.get('perfusion_ml_per_ml_min', 0.15))
        self.exchange_rate = self.config.get('exchange_rate', 1.0)

        # How a cell gets its oxygen. See OXYGEN_SUPPLY_MODES: the
        # default reproduces the shipped binary distribution, the
        # prototype reads the diffusion field instead.
        self.oxygen_supply = str(
            self.config.get('oxygen_supply', OXYGEN_KROGH_NEAREST))
        if self.oxygen_supply not in OXYGEN_SUPPLY_MODES:
            raise ValueError(
                f"oxygen_supply must be one of {OXYGEN_SUPPLY_MODES}, "
                f"not {self.oxygen_supply!r}")
        #: Set by :meth:`set_spatial_module`. Required by OXYGEN_FROM_FIELD
        #: and unused otherwise.
        self.spatial_module = None
        #: Counts the cells whose oxygen came from the field, so a run can
        #: prove the mode did something rather than assuming it. A flag
        #: that is accepted and then quietly ignored is this project's
        #: commonest defect.
        self.cells_supplied_from_field = 0

        # Network layout.
        #
        # 'radial' is the historical pattern and what every preset
        # before TissueSlab uses: n_capillaries spokes from r=20 um to
        # r=80 um about the domain centre, which suits the ring the
        # cellular module seeds and nothing else.
        #
        # 'slab' lays a staggered lattice of vessels along the
        # TissueSlab's long axis instead, sized from
        # cognisom.modules.tissue_slab.SLAB_SPEC -- the same spec the
        # cellular module fills and the immune module patrols -- at a
        # pitch chosen against exchange_radius so that no cell in the
        # slab is outside a Krogh cylinder. n_capillaries is IGNORED in
        # that mode: the vessel count is fixed by the pitch and the
        # slab's extent, because a count that did not match them would
        # leave part of the tissue unsupplied.
        #
        # 'section' is the same lattice over the tissue SECTION layout's
        # box (cognisom.modules.tissue_section). The pitch is a length,
        # so the slab's calibration against exchange_radius carries
        # over unchanged; only the box differs.
        self.layout = str(self.config.get('layout', 'radial'))
        self.slab_overrides = dict(self.config.get('slab', {}) or {})
        self.section_overrides = dict(self.config.get('section', {}) or {})

        # The per-cell O2 demand the Krogh calibration is anchored to:
        # the largest in the cellular module (normal cells, 0.15 /h).
        # Read by get_O2_at_position and by the lethal-corner test.
        self.reference_O2_demand = float(
            self.config.get('reference_O2_demand', 0.15)
        )

        # Statistics
        self.total_O2_delivered = 0.0
        self.total_glucose_delivered = 0.0
        self.total_waste_removed = 0.0
        self.hypoxic_regions = 0
        
        # Reference to cellular module
        self.cellular_module = None

        # Which capillary serves each cell, cached by cell id -- see
        # _nearest_capillary. Keyed on the position the answer was solved
        # at, so a cell that moves is re-solved rather than served a
        # stale vessel.
        self._nearest_cache: Dict[int, Tuple[Any, float, Any]] = {}
        # Bumped whenever the network changes, which invalidates every
        # cached assignment at once.
        self._network_version = 0
        self._cache_version = -1
    
    def initialize(self):
        """Initialize vascular network"""
        print("  Creating capillary network...")

        if self.layout == 'slab':
            self._initialize_slab_lattice()
        elif self.layout == 'section':
            self._initialize_section_lattice()
        else:
            self._initialize_radial()

        # Subscribe to events
        self.subscribe(EventTypes.CELL_DIVIDED, self.on_cell_divided)
        self.subscribe(EventTypes.CELL_DIED, self.on_cell_died)

    def _initialize_radial(self):
        """Spokes about the domain centre: the historical layout.

        Kept byte-for-byte, including the order of the np.random draws,
        because the Krogh calibration in _exchange_with_tissue was
        measured against this network and the ring the cellular module
        seeds around it.
        """
        # Create radial capillary pattern (from center outward)
        center = np.array([100.0, 100.0, 50.0])

        for i in range(self.n_capillaries):
            angle = 2 * np.pi * i / self.n_capillaries

            # Start near center
            start = center + np.array([
                20 * np.cos(angle),
                20 * np.sin(angle),
                np.random.uniform(-5, 5)
            ])

            # End at periphery
            end = center + np.array([
                80 * np.cos(angle),
                80 * np.sin(angle),
                np.random.uniform(-5, 5)
            ])

            self.add_capillary(start, end)

        print(f"    ✓ {self.n_capillaries} capillaries")
        print(f"    ✓ Radial network pattern")

    def _initialize_slab_lattice(self):
        """A staggered vessel lattice spanning the TissueSlab.

        The pitch is bounded by this module's own calibration, not
        chosen for looks: exchange_radius is the lethal corner and the
        zonation documented in _exchange_with_tissue puts the normoxic
        limit at 25 um, with only the NEAREST vessel contributing. So
        every cell has to be inside ~25 um of a vessel or it starves.
        tissue_slab.perfusion_report measures the distribution this
        produces, and the TissueSlab tests assert it.
        """
        from cognisom.modules.tissue_slab import (
            capillary_lattice, rng_from, slab_bounds, slab_spec,
        )

        spec = slab_spec(**self.slab_overrides)
        lo, hi = slab_bounds(
            spec['n_normal'], spec['n_cancer'],
            spacing=spec['spacing'],
            layers=spec['layers'],
            center=spec['center'],
        )
        segments = capillary_lattice(
            lo, hi,
            pitch=spec['vessel_pitch'],
            axis=spec['vessel_axis'],
            jitter=spec['vessel_jitter'],
            tilt=spec['vessel_tilt'],
            rng=rng_from(spec['seed']),
        )
        for start, end in segments:
            self.add_capillary(start, end)

        print(f"    ✓ {len(segments)} capillaries")
        print(f"    ✓ Slab lattice, {spec['vessel_pitch']:.0f} um pitch "
              f"along axis {spec['vessel_axis']}")
    
    def _initialize_section_lattice(self):
        """The same staggered lattice, over the section layout's box.

        The pitch is not re-derived: ``exchange_radius`` and the
        zonation in ``_exchange_with_tissue`` are properties of this
        module, not of a layout, so the 22 um the slab is calibrated to
        is the right pitch over any box. What changes is the box, which
        for a section depends on the POPULATION -- density is measured
        and only depth is free -- so the bounds are taken from
        ``section_bounds`` rather than from a constant.

        Note the section's box is the NOMINAL one, a superset of the
        cells actually placed, because a lumen bin declines its sites.
        That is the right box to perfuse: sizing the lattice to the
        realised extent would leave the outermost cells beyond the
        vasculature, and an unperfused rim is a silent failure.
        """
        from cognisom.modules.tissue_slab import capillary_lattice
        from cognisom.modules.tissue_section import (
            rng_from, section_bounds, section_spec,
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
        segments = capillary_lattice(
            lo, hi,
            pitch=spec['vessel_pitch'],
            axis=spec['vessel_axis'],
            jitter=spec['vessel_jitter'],
            tilt=spec['vessel_tilt'],
            rng=rng_from(spec['seed']),
        )
        for start, end in segments:
            self.add_capillary(start, end)

        print(f"    ✓ {len(segments)} capillaries")
        print(f"    ✓ Section lattice, {spec['vessel_pitch']:.0f} um pitch "
              f"along axis {spec['vessel_axis']}")

    def add_capillary(self, start, end):
        """Add capillary to network"""
        capillary_id = self.next_capillary_id
        self.next_capillary_id += 1
        
        capillary = Capillary(
            capillary_id=capillary_id,
            start=np.array(start, dtype=np.float32),
            end=np.array(end, dtype=np.float32)
        )
        
        self.capillaries[capillary_id] = capillary
        # A new vessel can become the nearest one for any cell, so every
        # cached assignment is now suspect. Only the two initializers
        # call this today; the bump is what keeps a future angiogenesis
        # path from silently reading a pre-angiogenic assignment.
        self._network_version += 1
        return capillary_id
    
    def set_cellular_module(self, cellular_module):
        """Link to cellular module for exchange"""
        self.cellular_module = cellular_module

    def set_spatial_module(self, spatial_module):
        """Link to the spatial module, whose oxygen field this module
        reads under :data:`OXYGEN_FROM_FIELD`."""
        self.spatial_module = spatial_module

    def _field_oxygen(self, position) -> Optional[float]:
        """The oxygen field's value at ``position``, or None.

        None means the field is genuinely unavailable, and the caller
        RAISES on it rather than falling back to the Krogh path. A
        prototype that silently reverts to the behaviour it was meant to
        replace would report the old distribution under the new mode's
        name, which is the one outcome worth preventing outright.

        OUT OF DOMAIN IS NOT ZERO. ``Field.get_concentration_at``
        returns 0.0 for a position outside the grid, which is
        indistinguishable from a genuinely anoxic voxel. Reading it as
        oxygen put cells at 0.00 mmHg while the field's own minimum was
        14.06 mmHg, and those fake-anoxic cells were the entire HP10
        statistic -- a measurement artefact wearing the costume of the
        result this mode exists to produce. So it raises instead: a
        tissue wider than the oxygen grid is a configuration error, and
        the only safe thing to do with it is stop.
        """
        spatial = self.spatial_module
        if spatial is None:
            return None
        field = getattr(spatial, 'fields', {}).get('oxygen')
        if field is None:
            return None
        idx = field._position_to_index(position)
        if not field._is_valid_index(idx):
            raise RuntimeError(
                f"a cell at {np.asarray(position).round(1).tolist()} sits "
                f"outside the oxygen field's {tuple(field.grid_size)} grid, "
                f"where get_concentration_at returns 0.0 -- which this mode "
                f"would otherwise record as anoxia. Enlarge the spatial "
                f"domain to cover the tissue, or use "
                f"{OXYGEN_KROGH_NEAREST!r}.")
        return float(field.get_concentration_at(position))


    def update(self, dt: float):
        """Update vascular system"""
        if not self.cellular_module:
            return
        
        # Blood is treated as an inexhaustible arterial reservoir. This
        # is an ASSUMPTION, not a result.
        #
        # Real tissue runs at an O2 extraction ratio of roughly 0.3, so
        # convective headroom over demand is about 1/0.3 = 3.3x -- not
        # orders of magnitude. A 3x rise in local demand or a 70% fall
        # in flow makes a capillary flow-limited, and that is a
        # principal mechanism of tumour hypoxia which this module
        # deliberately omits. A flow-limited regime, if ever wanted,
        # belongs HERE as an explicit per-step budget in unit.um^3.
        #
        # The reset is kept for a separate and dimensional reason: the
        # deleted `capillary.oxygen -= transfer` moved an intensive
        # level 1:1 between a ~1000 um^3 cell and a ~5000 um^3
        # capillary segment, which is wrong whether or not it is then
        # reset. Nothing decrements capillary.oxygen any more, so this
        # reset no longer discards bookkeeping -- there is none to
        # discard.
        for capillary in self.capillaries.values():
            capillary.oxygen = self.capillary_O2
            capillary.glucose = self.arterial_glucose
            capillary.testosterone = self.arterial_testosterone_nM
        
        # Exchange with cells: one pass over cells, each served by
        # its nearest capillary only -- see _exchange_with_tissue.
        # Classify BEFORE delivery. _check_hypoxia reads cell.oxygen, and
        # the post-delivery level carries an O(q*dt) optimistic offset,
        # so the flag would depend on the timestep the user picked. The
        # post-consumption level is C* exactly and is splitting-invariant.
        self._check_hypoxia()

        self._exchange_with_tissue(dt)
    
    @property
    def arterial_testosterone_nM(self) -> float:
        """Free plasma testosterone at the capillary wall, nM."""
        return self.serum_total_testosterone_nM * self.free_testosterone_fraction

    def _exchange_with_tissue(self, dt: float):
        """Deliver O2 and glucose to, and clear lactate from, every live
        cell, via the nearest capillary.

        UNITS
        -----
        cell.oxygen / capillary.oxygen are a DIMENSIONLESS normalised O2
        level on which ARTERIAL_O2_LEVEL = 0.21 means arterial 100 mmHg,
        i.e. 476.19 mmHg per unit. A capillary is held at
        CAPILLARY_O2_LEVEL = 0.084 = 40 mmHg, NOT at the anchor.

        This paragraph used to justify the anchor by observing that it
        "makes the 0.05 hypoxia flag 24 mmHg and the 0.02 death threshold
        9.5 mmHg, both physiological, so that is the mapping the code
        already implies". That argument was circular -- the anchor was
        read off two thresholds that were themselves unsourced -- and
        both thresholds have since moved: the death threshold to
        ANOXIC_O2_LEVEL (0.071 mmHg, Papandreou 2005) on 2026-10-26 and
        the hypoxia flag to HYPOXIC_O2_LEVEL (10 mmHg, the HP10 cut of
        the prostate electrode series) on 2026-12-13. The anchor stands
        on its own now: three constants in this engine round-trip to
        exact physical values only at 476.19 mmHg/unit (see
        tests/test_the_oxygen_scales_do_not_cross.py).

        glucose and lactate are mM. distance is um, dt is hours
        (division_time_normal = 24.0), so a coefficient multiplying a
        level-difference by dt must be a CONDUCTANCE in 1/h.

        WHAT WAS WRONG
        --------------
        The old expression was

            gradient = (capillary.oxygen - cell.oxygen) / (distance + 1)
            flux     = permeability_O2 * gradient * dt

        summed over 10 sample points per capillary. Three compounding
        errors:

        1. permeability_O2 is already a lumped conductance over the
           exchange path, so dividing by distance double-counted path
           length. The form is wrong too: around a LINE source the
           diffusive resistance goes as ln(r/Rc), never as r.
        2. Summing over sample points made delivery proportional to
           n_samples, a pure discretisation parameter, and accidentally
           restored most of what (1) removed. Life and death were
           decided by a loop bound.
        3. `capillary.oxygen -= transfer` moved an intensive quantity
           1:1 between compartments of unequal volume, and was then
           discarded by the arterial reset at the top of update().

        Net: a measured conductance of 0.0926 /h for a median normal
        cell against a demand of 0.15 /h, so the steady state
        0.21 - 0.15/0.0926 = -1.41 did not exist. Every cell in the
        Baseline scenario was dead by 9.5 h -- 90 deaths, 0 divisions --
        with 2.159 O2 units delivered over 24 h.

        THE MODEL
        ---------
        Each cell is a well-mixed compartment served by the nearest
        capillary:

            dC/dt = K(d) * (C_blood - C) - q
            C*    = C_blood - q / K(d)              (steady state)

        d is the perpendicular distance to the capillary SEGMENT. Only
        the NEAREST capillary contributes, which is not an
        approximation: the Krogh solution below is derived with a
        no-flux boundary at the tissue radius, i.e. it already assumes
        the neighbouring vessels supply the far side of the territory.
        Adding conductances over every capillary in range would
        double-count exactly that.

        THE CONDUCTANCE
        ---------------
        K(d) = permeability * shape(Rt)/shape(d) * exchange_rate, with

            shape(r) = Rt^2 ln(r/Rc) - (r^2 - Rc^2)/2

        the Krogh-cylinder drop profile (Capillary.conductance_weight).
        shape(Rt)/shape(d) is 1 at the tissue radius and rises towards
        the vessel wall. The prefactor M/2K of the Krogh solution
        cancels in that ratio, so the weight is pure geometry and is the
        same function for every zeroth-order species.

        CALIBRATION -- no free parameters
        ---------------------------------
        exchange_radius IS the Krogh radius, i.e. the lethal corner. Its
        defining property fixes each conductance outright: a cell at
        r = Rt, where the weight is exactly 1, must sit exactly at its
        death threshold. So

            permeability = q_max / (C_blood - C_death)

        O2:      max(0.15, 0.10) / (0.0840 - 0.00015) = 1.789 /h
        glucose: max(0.20, 0.50) / (5.00   - 0.50)    = 0.111 /h

        BOTH O2 INPUTS WERE STALE UNTIL 2026-12-13. C_blood was the
        ARTERIAL anchor, 100 mmHg, at a capillary wall; and C_death was a
        literal 0.02 that cellular_module retired on 2026-10-26 (commit
        02c2b6e) for ANOXIC_O2_LEVEL, 134x lower. The two errors pushed
        the conductance in the same direction, so the corrected value is
        2.27x the old one, and correcting the wall WITHOUT re-deriving it
        is what makes a tissue look anaemic: C* = C_blood - q/K shifts
        down by the whole 0.126 and a quarter of the cells cross their
        death threshold. Measured, ring, 24 h, seed 11: wall alone took
        138 alive to 100; wall AND conductance together keep all 138,
        at a median 28.2 mmHg instead of 69.7.

        q_max is the largest per-cell demand in cellular_module
        (_update_metabolism): O2 0.15 /h normal vs 0.10 /h cancer,
        glucose 0.20 mM/h normal vs 0.50 mM/h cancer. Taking the max is
        what makes the radius a genuine lethal corner for every cell
        type rather than for one of them.

        Two independent checks that this is not circular tuning:

        * Krogh's own numbers. At a resting tissue OCR of
          3 mL/100mL/min and K = D*alpha = 5.4e-10 mL/(cm s mmHg) with
          Rc = 4 um, the lethal corner for a 100 -> 5 mmHg drop is
          Rt = 89 um. The module's declared 50 um is the same order, so
          calling exchange_radius a Krogh radius is not a stretch.
        * Interstitial glucose. Nothing above targets a glucose level,
          yet the normal cells of the Baseline scenario settle at a mean
          4.18 mM against 5.0 mM arterial -- 84% of plasma, which is the
          measured interstitial fraction (80-95%). That number fell out
          of the lethal-corner condition.

        Lactate is a DIFFERENT transport process (MCT-mediated efflux
        and perfusive washout, not tissue-limited uptake) and must not
        inherit the glucose coefficient as it used to. It is calibrated
        instead to a stated target -- normal interstitial lactate
        1.5 mM -- giving 0.10 /h / 1.5 mM / weight(11.7 um) = 0.034 /h.

        WHAT THIS BUYS, AND WHAT IT DOES NOT
        ------------------------------------
        The resulting zonation is self-consistent and continuous, and
        the cutoff at exchange_radius is physically meaningful rather
        than a cliff BECAUSE the profile reaches the death threshold
        exactly there -- which is true only while the condition above is
        derived from the threshold that actually kills. It was not,
        between 2026-10-26 and 2026-12-13: the corner sat at 9.5 mmHg,
        134x above ANOXIC_O2_LEVEL, so a cell stepping past 50 um fell
        from 9.5 mmHg to nothing. That WAS a cliff, and the docstring
        said it was not. A
        hypoxic core is reachable by GEOMETRY, which is the honest
        mechanism, instead of by a tuned decay length.

        What this is NOT is first-principles transport, and that must
        not be claimed. With real coefficients this geometry is not
        O2-limited at all: D_O2 = 6.5e6 um^2/h equilibrates the measured
        median 11.7 um gap in ~13 ms, and convective supply comfortably
        exceeds the demand of this scenario. The module's own numbers
        say so too:
        at q = 0.15 /h a cell's entire O2 pool lasts 1.4 h, where real
        dissolved tissue O2 lasts ~6 s. cell.oxygen is a phenomenological
        hour-scale oxygen-sufficiency state matched to this engine's
        24 h division time, and the Krogh solution is used here to fix
        the SHAPE of its spatial dependence and the SCALE of its
        coefficients self-consistently -- not to claim the cell is
        solving a diffusion equation.

        STABILITY
        ---------
        Each transfer is clamped to the driving gradient, so a cell can
        never overshoot blood level however large K*dt is. The scheme is
        monotone and bounded by C_blood unconditionally: no CFL
        condition, no hyperoxia. The clamp is also what makes the
        d -> Rc limit correct, since K diverges there and the physical
        answer is "equilibrates within a step".
        """
        if not self.cellular_module or not self.capillaries:
            return

        # OXYGEN_FROM_FIELD replaces the oxygen half of this loop only.
        # Glucose and lactate keep the Krogh path below: this prototype
        # is about oxygen, and changing three species at once would make
        # any difference in outcome unattributable.
        from_field = self.oxygen_supply == OXYGEN_FROM_FIELD
        self.cells_supplied_from_field = 0

        for cell in self.cellular_module.cells.values():
            if not cell.alive:
                continue

            # Nearest capillary, by perpendicular distance to the segment.
            # Solved once per cell position, not once per step -- see
            # _serving_capillary for why that is sound and what it costs.
            cap, distance = self._serving_capillary(cell)

            # Oxygen from the field is set BEFORE the exchange-radius
            # cutoff, because the cells that cutoff excludes are exactly
            # the ones this mode exists for: under the Krogh path they
            # receive nothing and sit at zero, and in a real tumour they
            # are the viable hypoxic compartment.
            if from_field:
                level = self._field_oxygen(cell.position)
                if level is None:
                    raise RuntimeError(
                        f"oxygen_supply={OXYGEN_FROM_FIELD!r} needs the "
                        f"spatial module's oxygen field, and "
                        f"{'no spatial module was linked' if self.spatial_module is None else 'it has no oxygen field'}"
                        f". Call set_spatial_module() with a spatial module "
                        f"that solves 'oxygen', or use "
                        f"{OXYGEN_KROGH_NEAREST!r}. Not falling back: that "
                        f"would report the Krogh distribution under this "
                        f"mode's name.")
                cell.oxygen = level
                self.cells_supplied_from_field += 1

            if cap is None or distance >= cap.exchange_radius:
                continue

            # Krogh geometry factor, shared by all three species.
            weight = cap.conductance_weight(distance) * self.exchange_rate
            if weight <= 0.0:
                continue

            # O2 in. min(..., drive) forbids overshooting blood level.
            if not from_field:
                drive = cap.oxygen - cell.oxygen
                if drive > 0.0:
                    transfer = min(cap.permeability_O2 * weight * drive * dt,
                                   drive)
                    cell.oxygen += transfer
                    self.total_O2_delivered += float(transfer)

            # Glucose in.
            drive = cap.glucose - cell.glucose
            if drive > 0.0:
                transfer = min(cap.permeability_glucose * weight * drive * dt,
                               drive)
                cell.glucose += transfer
                self.total_glucose_delivered += float(transfer)

            # Lactate out, against a blood lactate of 0.
            drive = cell.lactate
            if drive > 0.0:
                removal = min(cap.permeability_lactate * weight * drive * dt,
                              drive)
                cell.lactate -= removal
                self.total_waste_removed += float(removal)
    
    def _nearest_capillary(self, position) -> Tuple[Optional[Capillary], float]:
        """The capillary serving ``position``, and the perpendicular
        distance to it.

        This is the single definition of "nearest", so the cached and
        freshly-solved paths cannot drift: the comparison is STRICT, so
        among equidistant vessels the first in network order wins, which
        is what the uncached loop did before the cache existed.
        """
        caps = list(self.capillaries.values())
        if not caps:
            return None, float('inf')
        cap = caps[0]
        distance = cap.distance_to(position)
        for other in caps[1:]:
            d = other.distance_to(position)
            if d < distance:
                cap, distance = other, d
        return cap, distance

    def _serving_capillary(self, cell) -> Tuple[Optional[Capillary], float]:
        """``_nearest_capillary`` for a cell, solved once per position.

        WHY THIS IS CACHED AT ALL
        -------------------------
        The assignment is a fact about GEOMETRY. The capillary network is
        built in ``initialize`` and nothing adds to it during a run, and a
        cell's position is fixed unless the opt-in mechanics module moves
        it (``cell_mechanics`` defaults off). So for the shipped
        configuration the nearest vessel is decided once per cell and then
        re-derived on every step forever: at 6,120 cells and 50 vessels
        that measured 17.9 s of the module's 18.8 s, in 6.1M calls to
        ``Capillary.distance_to`` whose cost is almost entirely numpy call
        overhead on three-element vectors.

        WHY IT CANNOT GO STALE
        ----------------------
        Neither premise is assumed; both are checked on every lookup.
        The key is the cell's position AS BYTES, so a cell the mechanics
        module moves is re-solved on the step it moves -- in-place
        mutation is caught as well as rebinding, which comparing array
        identity would miss. ``_network_version`` is bumped by
        ``add_capillary``, which drops every assignment at once, so a
        future angiogenesis path cannot serve a pre-angiogenic answer.

        WHAT IS STILL O(cells x capillaries)
        ------------------------------------
        The first step, and any step on which cells move. This turns a
        per-step cost into a one-off; it does not make the one-off cheap.
        If that ever matters, the exact fix is the candidate-filter shape
        used by ImmuneModule: a KD-tree over sample points along each
        segment bounds the true segment distance within the sample
        spacing, which gives a provable SUPERSET of the nearest vessel to
        hand to the strict loop above.
        """
        if self._cache_version != self._network_version:
            self._nearest_cache.clear()
            self._cache_version = self._network_version

        position = cell.position
        try:
            key = position.tobytes()
        except AttributeError:
            # A preset that stores positions as plain sequences.
            key = tuple(position)

        cached = self._nearest_cache.get(cell.cell_id)
        if cached is not None and cached[2] == key:
            return cached[0], cached[1]

        cap, distance = self._nearest_capillary(position)
        self._nearest_cache[cell.cell_id] = (cap, distance, key)
        return cap, distance

    def _check_hypoxia(self):
        """Check for hypoxic regions"""
        if not self.cellular_module:
            return
        
        hypoxic_cells = 0
        
        for cell in self.cellular_module.cells.values():
            if cell.alive and cell.oxygen < HYPOXIC_O2_LEVEL:  # < 10 mmHg
                hypoxic_cells += 1
        
        changed = hypoxic_cells != self.hypoxic_regions
        # Report the CURRENT count, always. The old guard only assigned
        # when hypoxic_cells > 0, so hypoxic_regions latched at its last
        # non-zero value and the dashboard metric could only ratchet up.
        self.hypoxic_regions = hypoxic_cells

        if hypoxic_cells > 0 and changed:
            self.emit_event(EventTypes.HYPOXIA_DETECTED, {
                'n_hypoxic_cells': hypoxic_cells,
                'severity': 'severe' if hypoxic_cells > 10 else 'moderate'
            })
    
    def get_distance_to_nearest_vessel(self, position: np.ndarray) -> float:
        """Get distance from position to nearest capillary"""
        # Exact perpendicular distance to each segment. The old
        # 10-sample-point scan over-reported distance by up to half the
        # sample spacing, which is 60um/9 = 6.7um for the default network.
        if not self.capillaries:
            return float('inf')
        return min(c.distance_to(position) for c in self.capillaries.values())
    
    def get_O2_at_position(self, position: np.ndarray) -> float:
        """Estimate O2 level at position based on vessel distance"""
        # The same Krogh steady state the exchange path produces, so
        # this estimator and the simulated field cannot disagree. The old
        # exp(-d/50um) cartoon was a second, independent O2 model.
        if not self.capillaries:
            return 0.0
        cap = min(self.capillaries.values(),
                  key=lambda c: c.distance_to(position))
        distance = cap.distance_to(position)
        if distance >= cap.exchange_radius:
            return 0.0
        K = (cap.permeability_O2 * cap.conductance_weight(distance)
             * self.exchange_rate)
        if K <= 0.0:
            return 0.0
        O2 = self.capillary_O2 - self.reference_O2_demand / K
        return float(max(0.0, min(self.capillary_O2, O2)))
    
    def get_state(self) -> Dict[str, Any]:
        """Return current vascular state"""
        if self.cellular_module:
            avg_cell_O2 = np.mean([c.oxygen for c in self.cellular_module.cells.values() 
                                   if c.alive])
            avg_cell_glucose = np.mean([c.glucose for c in self.cellular_module.cells.values() 
                                        if c.alive])
        else:
            avg_cell_O2 = 0
            avg_cell_glucose = 0
        
        return {
            'n_capillaries': len(self.capillaries),
            'total_length': sum(c.length for c in self.capillaries.values()),
            'avg_cell_O2': avg_cell_O2,
            'avg_cell_glucose': avg_cell_glucose,
            'total_O2_delivered': self.total_O2_delivered,
            'total_glucose_delivered': self.total_glucose_delivered,
            'total_waste_removed': self.total_waste_removed,
            'hypoxic_regions': self.hypoxic_regions
        }
    
    # Event handlers
    def on_cell_divided(self, data):
        """Handle cell division - increased demand"""
        # Could trigger angiogenesis if demand is high
        pass
    
    def on_cell_died(self, data):
        """Handle cell death - reduced demand"""
        # Drop the dead cell's vessel assignment. Nothing reads it again
        # -- the exchange loop skips dead cells before consulting the
        # cache -- so this only bounds the cache to the LIVE population
        # instead of to every cell that ever existed.
        self._nearest_cache.pop(data.get('cell_id'), None)


# Test
if __name__ == '__main__':
    from cognisom.core import SimulationEngine, SimulationConfig
    from cellular_module import CellularModule
    
    print("=" * 70)
    print("Vascular Module Test")
    print("=" * 70)
    print()
    
    # Create engine
    engine = SimulationEngine(SimulationConfig(dt=0.01, duration=1.0))
    
    # Register modules
    engine.register_module('cellular', CellularModule, {
        'n_normal_cells': 20,
        'n_cancer_cells': 5
    })
    
    engine.register_module('vascular', VascularModule, {
        'n_capillaries': 8,
        'exchange_rate': 1.0
    })
    
    # Initialize
    engine.initialize()
    
    # Link modules
    vascular = engine.modules['vascular']
    cellular = engine.modules['cellular']
    vascular.set_cellular_module(cellular)
    
    print("Modules linked")
    print()
    
    # Check initial O2 levels
    print("Initial cell O2 levels:")
    for cell_id, cell in list(cellular.cells.items())[:5]:
        distance = vascular.get_distance_to_nearest_vessel(cell.position)
        print(f"  Cell {cell_id}: O2={cell.oxygen:.3f}, distance={distance:.1f}μm")
    print()
    
    # Run simulation
    engine.run()
    
    # Get results
    print("\nVascular State:")
    vascular_state = vascular.get_state()
    for key, value in vascular_state.items():
        print(f"  {key}: {value}")
    
    print("\nCellular State:")
    cellular_state = cellular.get_state()
    for key, value in cellular_state.items():
        print(f"  {key}: {value}")
    
    print()
    print("=" * 70)
    print("✓ Vascular module working!")
    print("=" * 70)
