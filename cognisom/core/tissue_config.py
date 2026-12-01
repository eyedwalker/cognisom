"""Configuration dataclasses for tissue-scale simulation.

Defines all parameters for running a 1M-cell tissue simulation
across multiple GPUs, including grid shape, cell composition,
time stepping, diffusion fields, and safety limits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


#: Oxygen at a vessel, as a fraction of an atmosphere. 11% O2 = 84 mmHg: the
#: TOP of "physioxia", the range human organs actually sit in, measured across
#: tissues as 11% down to 1% O2 by Carreau et al., J Cell Mol Med 2011;
#: 15:1239-53, PMID 21251211. A capillary holds the tissue beside it at the
#: top of that band and the tissue between vessels falls through it.
#:
#: This was 0.21 -- 21% O2, 160 mmHg -- which is inspired AIR, and above even
#: alveolar gas. No capillary delivers it and no tissue sees it. Carreau's
#: review exists largely to make that point: "current in vitro
#: experimentations are usually performed in 19.95% O2, an artificial context
#: as far as oxygen balance is concerned... most of the experiments performed
#: in so-called normoxia might be dangerously misleading."
#:
#: The correction matters more than it looks. Absolute depletion is set by the
#: demand and the geometry and does not care what the supply is called, so
#: dividing the supply by ~2 doubles the depletion AS A FRACTION of it. That
#: is what decides whether a cell is hypoxic.
PHYSIOXIA_CEILING = 0.11

#: The bottom of the same band, 1% O2 = 7.6 mmHg, which is also about where
#: the radiobiological hypoxia line sits. Below this a cell is outside the
#: range any healthy human tissue occupies.
PHYSIOXIA_FLOOR = 0.01

#: Oxygen tension of the blood inside a capillary, 40 mmHg. SOURCED, and a
#: different quantity from the two above: physioxia describes what a TISSUE
#: sits at, and using the top of that band as the boundary condition at a
#: vessel is a category error -- it put the blood 2.1x above anything a
#: capillary carries. Wack et al. (Med Phys 2016;43(7):4113, PMID 27370131)
#: reset their vessels to exactly this value and varied it over 30-50 mmHg
#: (their Fig. 1) while fitting the same Michaelis-Menten sink used here.
#: Their oxygen diffusion coefficient, 2e-9 m^2/s, is this module's 2000
#: um^2/s to the digit, and their Michaelis-Menten constant P0 (0.5-4.8 mmHg,
#: default 2.0) brackets the 1 mmHg below -- which also settles the unit
#: question raised there, since their model is explicitly in mmHg.
CAPILLARY_PO2 = 40.0 / 760.0

#: Zeroth-order oxygen consumption of ONE cell occupying one 10 um voxel, in
#: field units per hour. From a Seahorse-typical 200 pmol/min per 1e6 cells
#: (3.33e-18 mol/cell/s): a 10 um voxel holds 2.21e-16 mol of O2 at 160 mmHg,
#: so one cell empties it in 66 s, and the rate is scale-free -- halving the
#: supply halves the content too, leaving this number unchanged.
#:
#: It was 0.15/h, i.e. 76x lower. The published single-cell OCR range is about
#: 1e-18 to 1e-16 mol/cell/s, so this is a central estimate and a factor of 3
#: either way is still inside the literature -- and it has since been pushed
#: to the top of that allowance, from 11.41 (2.41 mmHg/s) to 37.9
#: (8.0 mmHg/s), by two measurements that cannot both hold below it.
#:
#: The argument needs no geometry at all. At steady state every molecule the
#: tissue burns arrived in blood, so
#:
#:     consumption = perfusion x blood oxygen content x extraction
#:
#: and vessel spacing, radius, arrangement and Krogh radius all cancel.
#: Human prostate carcinoma sits at a median 2.4 mmHg (Movsas et al., Am J
#: Clin Oncol 2001;24(5):458-61, PMID 11586096; 11,944 electrode readings in
#: 59 patients, each their own muscle control) -- the blood arrives
#: nearly stripped, so extraction is ~100%. Measured prostate perfusion is
#: 0.07-0.55 mL/mL/min (PMID 30510847). Those two together imply a
#: consumption of at least 6.1 mmHg/s, and solving the transport properly
#: rather than by mass balance puts the figure at 8.0. Below that the two
#: measurements are simply inconsistent.
#:
#: 8.0 mmHg/s is inside Gullino's in vivo range of 2.7-11.1 (Cancer Res
#: 1967;27:1020-30) and above Wack's fitted 2.2-4.5 -- which is where Wack
#: says the truth should lie, since their 2D geometry ignores out-of-plane
#: vessels and so "might lead to an underestimation of tissue oxygenation",
#: biasing the fitted rate downward.
#:
#: This is a calibration, not a prediction: it was chosen to close the
#: budget. What makes it more than a free parameter is that two independent
#: measurements forced it, and it landed inside a third.
OXYGEN_Q_PER_HOUR = 37.9

#: And for glucose, in mM per hour per cell per 10 um voxel. Derived rather
#: than measured directly: BNID 102644 (Rathmell et al., J Immunol) gives 2-3
#: nmol O2 per nmol glucose in T cells, so the same OCR implies 1.33e-18 mol
#: glucose/cell/s, which empties a voxel's 5 mM in 3750 s. It was 0.2, i.e.
#: 24x lower. See DiffusionFieldConfig.glucose for the BioNumbers record that
#: was rejected in favour of this derivation.
GLUCOSE_Q_MM_PER_HOUR = 4.80


@dataclass
class DiffusionFieldConfig:
    """Configuration for a single diffusion field."""
    name: str
    diffusion_coeff: float    # um^2/s
    initial_value: float      # Initial uniform concentration
    # NOTE: neither of the next two is read by any solver -- they are declared
    # here and only ever serialised by to_dict. The diffusion solvers write the
    # interior and leave every face at its current value, which is a Dirichlet
    # condition, not the Neumann this claims. Left as-is rather than silently
    # reinterpreted; changing the boundary condition is a modelling decision.
    boundary_type: str = "neumann"  # neumann or dirichlet -- NOT IMPLEMENTED
    degradation_rate: float = 0.0   # 1/s, exponential decay -- NOT IMPLEMENTED

    #: First-order uptake per cell, in 1/h, following the convention
    #: ``spatial_module.add_uptake`` argues for: k = q_volumetric / C_arterial,
    #: so that at the arterial concentration the consumption equals the
    #: measured zeroth-order rate. A zeroth-order sink cannot be used in a
    #: steady-state solve -- it drives the concentration negative wherever
    #: demand exceeds supply -- which is why this is first order.
    #:
    #: Rates accumulate within a voxel, so a voxel holding several cells
    #: consumes proportionally more.
    #:
    #: Only used by the implicit solver. The explicit ``step()`` ignores
    #: sources and sinks entirely, which is why tissue diffusion was a no-op:
    #: uniform initial fields with nothing consuming leave the Laplacian
    #: identically zero at every step.
    uptake_per_cell_per_hour: float = 0.0

    #: Half-saturation concentration for the sink, in this field's own units.
    #: Above 0 the sink saturates -- Vmax * C / (km + C), with Vmax set so the
    #: draw at ``initial_value`` is exactly ``uptake_per_cell_per_hour`` -- and
    #: the note above about first order no longer applies: a saturating sink
    #: shuts itself off as the field approaches zero, so it cannot drive the
    #: concentration negative, which is the one reason the rate was linearised
    #: in the first place. Backward Euler on it has a closed-form positive
    #: root; see ``implicit_diffusion._uptake_field_step``.
    #:
    #: It is not a refinement. A first-order sink draws hardest where the
    #: field is richest -- the voxels against a vessel wall -- and weakest in
    #: the tissue between vessels, so it relaxes to an exponential with no
    #: front and no anoxic core at any rate. The gradient that a Krogh
    #: geometry is supposed to produce needs the near-constant draw that
    #: saturation gives.
    uptake_km: float = 0.0

    #: Solve this field for its steady state each engine step instead of
    #: advancing it by dt. Right whenever the field relaxes much faster than
    #: the cells it feeds: oxygen crosses the 60 um gap between capillaries in
    #: L^2/D = 1.8 s against a 180 s step, so it has settled a hundred times
    #: over before the cells have aged once. The transient is not observable
    #: and stepping only pays the reaction-splitting error, which at the
    #: engine's own step over-states the depletion by 312x -- while leaving
    #: every voxel inside 0.71% of arterial, which is why it reads as fine.
    #:
    #: Do NOT set this for a field whose own history matters. A chemokine
    #: gradient that cells build up and follow over hours is a transient, and
    #: replacing it with its steady state would delete the memory the
    #: behaviour depends on.
    steady_state: bool = False

    @staticmethod
    def oxygen() -> DiffusionFieldConfig:
        # q = 0.15 (the archetypes' highest oxygen_consumption), C_art = 0.21.
        #
        # km = 1 mmHg / 760 mmHg per atm. Mitochondrial respiration holds a
        # near-maximal rate down to about 1 mmHg -- cytochrome c oxidase's own
        # half-saturation is lower still, a fraction of a mmHg -- so across
        # the whole range this field occupies the draw is set by the cell's
        # demand and not by the supply. Two orders below the supply is the
        # whole point: it makes the sink flat where the tissue is perfused and
        # zero only where oxygen has actually run out.
        #
        # This field's unit is not recorded anywhere, and the two readings of
        # it disagree about this number. Read as an atmosphere fraction, 0.21
        # is inspired air (160 mmHg) and km is 1/760 = 0.0013. Read as a
        # dimensionless level anchored at arterial BLOOD (~95 mmHg), which is
        # what ``uptake_per_cell_per_hour = q/C_art`` and cellular_module's
        # ``oxygen < 0.02`` death test both behave like, km would be
        # 0.21/95 = 0.0022. The two differ by 1.7x and nothing here
        # distinguishes them; both sit ~100-160x below the supply, which is
        # the only property the sink's behaviour depends on. Pinning the unit
        # down is worth doing, and would move this by less than 2x.
        return DiffusionFieldConfig(
            "oxygen", diffusion_coeff=2000.0,
            initial_value=CAPILLARY_PO2,
            uptake_per_cell_per_hour=OXYGEN_Q_PER_HOUR / CAPILLARY_PO2,
            uptake_km=1.0 / 760.0,
            steady_state=True)

    @staticmethod
    def glucose() -> DiffusionFieldConfig:
        # q = 0.2 (archetypes' glucose_consumption), C_art = 5.0.
        #
        # NO km, and that is now sourced rather than assumed. Brahm 1983
        # (J Physiol 339:339-54, PMID 6887027) measured glucose transport in
        # human erythrocytes at 38 C and found simple Michaelis-Menten
        # kinetics with K1/2 = 6.7 mM for self-exchange and 8.2 mM for net
        # efflux. Both sit ABOVE the 5 mM supply this field starts from, so
        # the transporter is NOT saturated at physiological glucose and uptake
        # varies with concentration across the whole range -- which is what a
        # first-order sink says. Oxygen is the opposite case, km two orders
        # BELOW supply, and is the one that needs the saturating form.
        #
        # The widely repeated "GLUT1 Km is about 1 mM, so transport runs at an
        # essentially constant rate" is a low-temperature result. GLUT1 is
        # kinetically asymmetric -- influx and efflux have different apparent
        # affinities -- and the asymmetry collapses as temperature rises:
        # Brahm found the maximal self-exchange flux and maximal net efflux
        # IDENTICAL at 38 C, and about threefold apart at 10 C. Taking the
        # 1 mM figure would have made this sink look saturated when at body
        # temperature it is not.
        #
        # The RATE, by contrast, is about 24x too low, by the same kind of
        # estimate that put oxygen 76-228x low. BNID 102644 (Rathmell et al.,
        # J Immunol) measures 2-3 nmol oxygen per nmol glucose in T cells, so
        # a cell respiring at a Seahorse-typical 3.3e-18 mol O2/s consumes
        # about 1.3e-18 mol glucose/s, which in a 10 um voxel is 4.75 mM/h
        # against the 0.2 mM/h configured here. Left as it is, because the
        # calibration is a biology decision; the arithmetic is recorded so it
        # is an informed one.
        #
        # Not used: BNID 110890 offers "typical glucose consumption 0.2
        # pmol/hour/cell", which is 200 mM/h in a 10 um voxel -- 42x more than
        # the oxygen figure permits at any O2:glucose ratio. Its reference is
        # a paper on thermometry in single cells quoting the number from
        # unnamed primary sources, so it is third-hand, and it is the higher
        # of the two.
        #
        # steady_state: glucose crosses the 60 um intervessel gap in
        # L^2/D = 6 s against a 180 s step, so like oxygen it is settled long
        # before the cells have aged once. It also ran at D*dt/dx^2 = 216,
        # where the directional error is large, and the guard said so.
        return DiffusionFieldConfig(
            "glucose", diffusion_coeff=600.0, initial_value=5.0,
            uptake_per_cell_per_hour=GLUCOSE_Q_MM_PER_HOUR / 5.0,
            steady_state=True)

    @staticmethod
    def cxcl12() -> DiffusionFieldConfig:
        # A chemokine is secreted, not consumed, so it carries no uptake. The
        # secretion side is still not modelled, so this field stays uniform.
        return DiffusionFieldConfig(
            "cxcl12", diffusion_coeff=100.0, initial_value=0.0)


# Default prostate tissue cell type composition.
#
# These are estimates. They are ten round numbers summing to 1.00 and no
# paper is behind any of them, which is worth saying plainly rather than
# leaving to be discovered.
#
# DO NOT SOURCE THEM FROM A SINGLE-CELL ATLAS. That is the obvious move
# -- CZ CELLxGENE carries 87,105 normal prostate cells, each with a Cell
# Ontology term -- and it does not work, because scRNA-seq composition
# is a property of the dissociation protocol as much as of the tissue.
# Measured, after rolling those cells up through CL to these archetypes,
# four datasets of NORMAL prostate report luminal anywhere from 7.3% to
# 89.0% and basal from 11.0% to 76.2%. The worst disagreement between
# this dict and the atlas is 2.5x; the disagreement among the atlas's
# own datasets is 12x. Splitting by preparation shows it is not random:
# smooth muscle is 3.7x higher in nuclei and T cells 3.1x higher in
# whole cells, because matrix-embedded cells are lost on dissociation
# and lymphocytes come free easily.
#
# cognisom/library/tissue_composition.py is that measurement, kept
# runnable, with the two traps that nearly produced a confident wrong
# correction: CL files luminal and basal prostate epithelium as siblings
# with IDENTICAL ancestors, so a graph rollup cannot separate 45% of
# this dict; and three defensible rollups of the same cells disagreed on
# the DIRECTION of the error for fibroblast, smooth muscle and basal.
#
# What would source it is stereology on intact tissue (Bartsch, J Urol
# 1979; Arenas, Int J Androl, 281 autopsy prostates) or spatial
# transcriptomics. One conversion is needed and is not a detail: those
# report VOLUME fractions and this is a NUMBER fraction, so a published
# volume fraction read straight in would seed far too many large cells.
DEFAULT_COMPOSITION: Dict[str, float] = {
    "luminal_secretory": 0.30,
    "basal": 0.15,
    "fibroblast": 0.15,
    "smooth_muscle": 0.10,
    "endothelial": 0.08,
    "cancer_epithelial": 0.10,
    "t_cell": 0.05,
    "macrophage": 0.04,
    "nk_cell": 0.02,
    "neuroendocrine": 0.01,
}


#: Archetype -> the entity-library row its parameters are read from. The
#: store matches names exactly and case-sensitively, so without this table no
#: archetype key finds a row. The immune archetypes read the rows the immune
#: module reads (modules/immune_module.LINEAGE_ENTITY), the macrophage the
#: unpolarized cell_type row. smooth_muscle and cancer_epithelial have no row
#: -- "Prostate cancer stem cell" is a stem cell, not bulk tumour epithelium
#: -- so they always take the config default.
ARCHETYPE_ENTITY: Dict[str, Tuple[str, str]] = {
    "luminal_secretory": ("Luminal epithelial cell", "cell_type"),
    "basal": ("Basal epithelial cell", "cell_type"),
    "fibroblast": ("Stromal fibroblast", "cell_type"),
    "endothelial": ("Endothelial cell", "cell_type"),
    "neuroendocrine": ("Neuroendocrine cell", "cell_type"),
    "macrophage": ("Macrophage", "cell_type"),
    "t_cell": ("CD8+ Effector T cell", "immune_cell"),
    "nk_cell": ("NK cell", "immune_cell"),
    # These two were absent, and between them they are a FIFTH of the
    # default composition. cancer_epithelial is the malignant
    # compartment -- what displays the neoantigen, what gets killed,
    # what downregulates MHC-I -- and it had no entity, so every cancer
    # cell in every run was the flat cell_radius_um fallback with
    # nothing behind it to curate or cite.
    "cancer_epithelial": ("Prostatic adenocarcinoma cell", "cell_type"),
    "smooth_muscle": ("Prostatic smooth muscle cell", "cell_type"),
}


@dataclass
class TissueScaleConfig:
    """Master configuration for tissue-scale simulation."""

    # ── Scale ──────────────────────────────────────────────────
    n_cells: int = 1_000_000
    grid_shape: Tuple[int, int, int] = (500, 500, 500)
    #: um per voxel. A SECOND COPY of what grid_shape and tissue_size_um
    #: already determine, kept because it is serialised, and checked in
    #: __post_init__ because this repo has been bitten by exactly this shape
    #: of duplication: scale_um was a second copy of a cell radius, it had no
    #: provenance, and it broke only where a real radius had landed and
    #: nobody updated the other copy.
    #:
    #: The failure here would be quieter and worse. Every length-dependent
    #: quantity reads this one number -- the diffusion length, the vessel
    #: spacing, the uptake binned per voxel, and the resolution handed to
    #: steady_diffusion -- so a grid_shape changed without it leaves the
    #: solver answering a well-posed question about the wrong tissue.
    resolution_um: float = 10.0
    tissue_size_um: Tuple[float, float, float] = (5000.0, 5000.0, 5000.0)

    # ── Multi-GPU ──────────────────────────────────────────────
    n_gpus: int = 8
    ghost_width_voxels: int = 2       # Ghost layers for diffusion stencil
    ghost_width_cells_um: float = 30.0  # Ghost region for cell mechanics

    # ── Time stepping ──────────────────────────────────────────
    dt: float = 0.01                   # hours per step
    duration: float = 24.0             # total simulation hours
    diffusion_substeps: int = 5        # per main step

    #: Use the unconditionally stable implicit (ADI) diffusion solver.
    #:
    #: The explicit scheme cannot integrate this configuration correctly at
    #: any cost: with dt converted to seconds as the coefficients require,
    #: D*dt/dx^2 = 720 for oxygen against an explicit 3-D limit of 1/6, so
    #: stability needs 4320 substeps per step rather than 5 -- about 1286 h
    #: for a 24 h run against max_runtime_hours below. See
    #: cognisom/gpu/implicit_diffusion.py.
    #:
    #: With the implicit solver, diffusion_substeps above is an ACCURACY knob
    #: rather than a stability requirement: per-voxel uptake is operator-split
    #: and carries an error of order k*dt, measured at 0.71% with one substep
    #: and 0.14% with five.
    #:
    #: Those percentages are of the FIELD, and reading them as an accuracy is
    #: the mistake this comment used to invite. What an oxygen field is for is
    #: the DEPLETION, and at the configured consumption rate the true depletion
    #: is 4.77e-06 against a field of 0.21 -- so an error worth 0.71% of the
    #: field is three hundred times the whole quantity of interest. Measured
    #: against an exact Newton solve of the same operator, the stepped scheme
    #: settles at a depletion of 1.49e-03 where the truth is 4.77e-06: over by
    #: 312x, while every voxel still sits inside 0.71% of arterial and the
    #: field still looks almost uniform. More substeps do not rescue it --
    #: reaching 10% of the true depletion needs about 7,000 per engine step.
    #: Use the steady-state solver instead (steady_state on the field config,
    #: with steady_interval below); see cognisom/gpu/steady_diffusion.py.
    implicit_diffusion: bool = True
    mechanics_substeps: int = 10       # per main step

    # ── Diffusion fields ───────────────────────────────────────
    fields: Dict[str, DiffusionFieldConfig] = field(default_factory=lambda: {
        "oxygen": DiffusionFieldConfig.oxygen(),
        "glucose": DiffusionFieldConfig.glucose(),
        "cxcl12": DiffusionFieldConfig.cxcl12(),
    })

    # ── Cell biology ───────────────────────────────────────────
    initial_composition: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_COMPOSITION)
    )
    cell_radius_um: float = 5.0       # Radius of any archetype without its own
    #: Per-archetype radius in um, for archetypes with something better than
    #: the default. Filled by resolve_radii_from_library when the config is
    #: built, or set directly, and serialised with the config so a remote run
    #: uses the same radii without the library.
    archetype_radius_um: Dict[str, float] = field(default_factory=dict)
    #: archetype -> where its radius came from: "config", the library row
    #: with the value's grade and citation, or why the library gave none
    #: (and cell_radius_um applies).
    archetype_radius_source: Dict[str, str] = field(default_factory=dict)
    #: Division periods, hours. The measured normal:cancer turnover ratio
    #: is 7.5:1 -- normal prostate epithelium labels at 0.12% against
    #: adenocarcinoma's 0.90% (Meyer 1982, PMID 6185700), which at a ~10 h
    #: S phase is ~8,333 h against ~1,111 h. This pair carries that ratio
    #: on a compressed scale; see CellularModule.division_time_normal for
    #: why the scale is compressed and the real numbers are not used.
    #: This used to be 48.0/12.0, a 4:1 ratio, so normal tissue here
    #: proliferated 1.875x too fast relative to cancer.
    division_time_normal_hr: float = 90.0
    division_time_cancer_hr: float = 12.0
    #: Start cells staggered over the steady-state age distribution
    #: (core.cell_cycle) rather than all at age 0, which made each lineage
    #: divide on one step.
    asynchronous_cell_cycle: bool = True

    # ── Module toggles ─────────────────────────────────────────
    enable_ode: bool = True            # Intracellular ODE (AR signaling)
    enable_ssa: bool = False           # Stochastic gene expression
    enable_mechanics: bool = True      # Cell-cell forces
    enable_diffusion: bool = True      # 3D concentration fields
    enable_cell_cycle: bool = True     # Division/death
    enable_immune: bool = False        # Immune response module

    # ── Visualization ──────────────────────────────────────────
    snapshot_interval_steps: int = 100
    max_viz_cells: int = 100_000       # Subsample for rendering
    stream_positions: bool = True
    stream_fields: bool = True

    # ── Execution ──────────────────────────────────────────────
    execution_mode: str = "local"      # "local" (CPU/single GPU) or "remote" (Lambda)
    #: Seed for every random draw in a run: the initial tissue, division
    #: placement, mechanics noise and the visualisation subsample each take
    #: their own stream from it. Same seed and configuration, same run.
    seed: int = 0

    # ── Safety (Lambda Labs) ───────────────────────────────────
    max_runtime_hours: float = 2.0     # Hard auto-terminate limit

    #: Re-solve the steady fields every N steps instead of every step. 1 is
    #: every step and is the default, because the alternative is a silent
    #: approximation.
    #:
    #: It is a cheap one when it is wanted. The solve is instantaneous in
    #: simulated time -- that is the point of it -- so what changes between
    #: steps is only where the cells are, and they move about a micrometre
    #: against a 10 um voxel. Measured on a 24^3 grid with an anoxic core, the
    #: solved field moves 0.6-1.2% of its own depletion per step, so an
    #: interval of N leaves the field roughly N percent stale. Against
    #: consumption rates known to a factor of 24 (glucose) to 228 (oxygen)
    #: that is not the dominant error -- but it IS an error the solve does not
    #: otherwise have, so it is opt-in and the engine reports the cost that
    #: would justify it.
    #:
    #: It is also the only lever available. A coarser field grid looks like the
    #: obvious saving -- oxygen varies on a 60 um scale and is resolved at
    #: 10 um -- and it is not one: a vessel is marked as whole voxels, so a
    #: capillary is one voxel wide and coarsening the grid widens every
    #: capillary and raises the vessel volume fraction as dx^2. See
    #: tests/test_a_vessel_is_one_voxel_wide.py.
    steady_interval: int = 1
    #: Speed of blood in the capillaries, um/s -- or None, which is the
    #: model as it stood: every vessel voxel held at CAPILLARY_PO2 along
    #: its whole length, an infinite reservoir. That is defensible while
    #: the vasculature is dense (at 60 um spacing the tissue draws 9% of
    #: what flows past) and it is exactly wrong in the hypoxic regime
    #: this platform exists to study: measured prostate carcinoma sits at
    #: a median 2.4 mmHg (Movsas, PMID 11586096) and a constant vessel
    #: reaches that only by extracting ~77% of its oxygen, sustained.
    #:
    #: Set, the blood depletes as it flows (gpu/vessel_transport), and
    #: this becomes the controlling variable. Calibrated against Movsas
    #: at measured 80 um spacing and a 1 mm capillary, with the inlet at
    #: capillary_inlet_po2_mmhg:
    #:
    #:     500 um/s   textbook red-cell velocity   median 50 mmHg
    #:     162 um/s   periprostatic MUSCLE          30.0 mmHg (measured 30.0)
    #:      48 um/s   prostate CARCINOMA             2.4 mmHg (measured 2.4)
    #:
    #: Those are unit-cell figures. Run through this engine -- 60 um
    #: spacing, 70% of voxels holding a cell, per-cell rather than
    #: uniform uptake -- the muscle figure transfers exactly (30.5) and
    #: the carcinoma one does not: 48 um/s is fully exhausted at 0.3
    #: mmHg with 65% of the tissue under 10, 2.4 mmHg sits near 55 um/s,
    #: and 60 um/s gives 6.9, close to Milosevic's 5.2 for normal-
    #: appearing prostate. The exhausted end is steep, so take the
    #: carcinoma value as "around 50" here, not 48.
    #:
    #: Two things the number depends on that are not in it. Consumption
    #: is per cell occupying a voxel, so a grid seeded with few cells
    #: barely consumes and no perfusion will make it hypoxic -- 3,000
    #: cells in 24x24x100 left 48 um/s at a median of 42.6 mmHg. And
    #: extraction scales with vessel length over velocity, so the
    #: figures are for the calibration's 1 mm capillary.
    #:
    #: Read "velocity" as an effective perfusion: it lumps red-cell speed
    #: with the fraction of vessels that flow at all, and the latter is
    #: the likelier mechanism (tumour vessels that DO flow run at near
    #: normal speed, PMID 10867458).
    capillary_velocity_um_per_s: Optional[float] = None
    #: Tension of blood entering a capillary, mmHg. Arterial, and the
    #: value vessel_transport.ARTERIAL_PO2_MMHG carries; a test holds the
    #: two equal so this is not a second copy that drifts. This is NOT
    #: CAPILLARY_PO2 (40 mmHg): that is Wack's constant for a vessel
    #: that does not deplete, and at the calibrated velocities the blood
    #: here passes through 40 on its way down.
    capillary_inlet_po2_mmhg: float = 95.0
    budget_usd: float = 80.0           # Max spend per session
    disconnect_timeout_min: int = 10   # Auto-terminate if dashboard disconnects

    def __post_init__(self) -> None:
        """Refuse a geometry that disagrees with itself.

        ``resolution_um`` must equal tissue_size_um / grid_shape on every
        axis. It is not derived automatically because it is serialised and
        read back by ``from_json``, so the two can drift; this makes the drift
        loud instead of silent. The 1e-6 um tolerance allows for a float
        round-trip through JSON and nothing else.
        """
        implied = [size / count
                   for size, count in zip(self.tissue_size_um,
                                          self.grid_shape)]
        if any(abs(value - implied[0]) > 1e-6 for value in implied):
            raise ValueError(
                f"non-cubic voxels: tissue_size_um="
                f"{tuple(self.tissue_size_um)} over grid_shape="
                f"{tuple(self.grid_shape)} gives "
                f"{[round(v, 6) for v in implied]} um per axis. The diffusion "
                "stencil and every length in the engine assume one resolution "
                "for all three axes."
            )
        if abs(implied[0] - self.resolution_um) > 1e-6:
            raise ValueError(
                f"resolution_um={self.resolution_um} disagrees with "
                f"tissue_size_um={tuple(self.tissue_size_um)} over "
                f"grid_shape={tuple(self.grid_shape)}, which implies "
                f"{implied[0]:g} um per voxel. Every length in the simulation "
                "reads resolution_um, so the two have to agree: set it to the "
                "implied value, or change the grid or the tissue size."
            )

    @property
    def total_steps(self) -> int:
        return int(self.duration / self.dt)

    def radius_for(self, archetype: str) -> float:
        """Radius of ``archetype`` in um."""
        return float(self.archetype_radius_um.get(archetype, self.cell_radius_um))

    def resolve_radii_from_library(self, resolver=None) -> "TissueScaleConfig":
        """Take each archetype's radius from the entity library where it is evidence.

        A value is used only if the resolver passes it -- simulation grade,
        in um, not a placeholder. Every cell row's radius except a few
        curated ones is a placeholder halved from a scale_um nobody
        measured, and reading those would resize most of the tissue on no
        evidence. An archetype already in archetype_radius_um keeps its
        value: explicit config outranks the library. Fails soft -- with no
        library the config is unchanged and says so. Returns self.

        These radii are the engine's physics -- the contact range, the
        mechanics bucket, daughter placement and volume exclusion -- so a
        sourcing pass that writes a MEASURED radius resizes the simulated
        cell, not only the drawn one. As the library stands (2026-10-27)
        that is the macrophage at 10.6 um (PMID:9400735) and, since
        ``seed_cell_size``, cancer_epithelial 5.35 um (a circulating
        tumour cell, PMID:23626725; the record calls it a probable
        underestimate of the in-situ cell), t_cell 5.65 um (a 72 h
        CD3/CD28 blast, PMID:39273504) and nk_cell 4.15 um (IL-2-cultured,
        PMID:21103395), each in place of the 5.0 um fallback. The resolver
        does not read the row's ``diameter_convention``: a suspension
        measurement sizes the in-situ archetype until a tissue-section
        measurement replaces it, and the source string names the paper.
        """
        if resolver is None:
            try:
                from cognisom.genomics import parameter_resolver
                resolver = parameter_resolver.shared_resolver()
            except Exception:                              # pragma: no cover
                resolver = None
        for archetype in self.initial_composition:
            if archetype in self.archetype_radius_um:
                self.archetype_radius_source.setdefault(archetype, "config")
                continue
            row = ARCHETYPE_ENTITY.get(archetype)
            if row is None:
                self.archetype_radius_source[archetype] = "no library row"
                continue
            if resolver is None:
                self.archetype_radius_source[archetype] = "library unavailable"
                continue
            name, entity_type = row
            pv, note = resolver.sourced_value(name, entity_type, "radius_um")
            if pv is not None:
                self.archetype_radius_um[archetype] = float(pv.value)
            self.archetype_radius_source[archetype] = f"{name}: {note}"
        return self

    @property
    def n_fields(self) -> int:
        return len(self.fields)

    def to_json(self) -> str:
        """Serialize to JSON for remote execution."""
        d = {
            "n_cells": self.n_cells,
            "grid_shape": list(self.grid_shape),
            "resolution_um": self.resolution_um,
            "tissue_size_um": list(self.tissue_size_um),
            "n_gpus": self.n_gpus,
            "ghost_width_voxels": self.ghost_width_voxels,
            "ghost_width_cells_um": self.ghost_width_cells_um,
            "dt": self.dt,
            "duration": self.duration,
            "diffusion_substeps": self.diffusion_substeps,
            "implicit_diffusion": self.implicit_diffusion,
            "mechanics_substeps": self.mechanics_substeps,
            "fields": {
                name: {
                    "name": fc.name,
                    "diffusion_coeff": fc.diffusion_coeff,
                    "initial_value": fc.initial_value,
                    "boundary_type": fc.boundary_type,
                    "uptake_per_cell_per_hour": fc.uptake_per_cell_per_hour,
                    "degradation_rate": fc.degradation_rate,
                }
                for name, fc in self.fields.items()
            },
            "initial_composition": self.initial_composition,
            "cell_radius_um": self.cell_radius_um,
            "archetype_radius_um": dict(self.archetype_radius_um),
            "archetype_radius_source": dict(self.archetype_radius_source),
            "asynchronous_cell_cycle": self.asynchronous_cell_cycle,
            "enable_ode": self.enable_ode,
            "enable_ssa": self.enable_ssa,
            "enable_mechanics": self.enable_mechanics,
            "enable_diffusion": self.enable_diffusion,
            "enable_cell_cycle": self.enable_cell_cycle,
            "enable_immune": self.enable_immune,
            "snapshot_interval_steps": self.snapshot_interval_steps,
            "max_viz_cells": self.max_viz_cells,
            "execution_mode": self.execution_mode,
            "steady_interval": self.steady_interval,
            "capillary_velocity_um_per_s": self.capillary_velocity_um_per_s,
            "capillary_inlet_po2_mmhg": self.capillary_inlet_po2_mmhg,
            "seed": self.seed,
            "max_runtime_hours": self.max_runtime_hours,
            "budget_usd": self.budget_usd,
            "disconnect_timeout_min": self.disconnect_timeout_min,
        }
        return json.dumps(d)

    @classmethod
    def from_json(cls, data: str) -> TissueScaleConfig:
        """Deserialize from JSON."""
        d = json.loads(data)
        config = cls(
            n_cells=d.get("n_cells", 1_000_000),
            grid_shape=tuple(d.get("grid_shape", [500, 500, 500])),
            resolution_um=d.get("resolution_um", 10.0),
            tissue_size_um=tuple(d.get("tissue_size_um", [5000, 5000, 5000])),
            n_gpus=d.get("n_gpus", 8),
            ghost_width_voxels=d.get("ghost_width_voxels", 2),
            ghost_width_cells_um=d.get("ghost_width_cells_um", 30.0),
            dt=d.get("dt", 0.01),
            duration=d.get("duration", 24.0),
            diffusion_substeps=d.get("diffusion_substeps", 5),
            implicit_diffusion=d.get("implicit_diffusion", True),
            mechanics_substeps=d.get("mechanics_substeps", 10),
            initial_composition=d.get("initial_composition", dict(DEFAULT_COMPOSITION)),
            cell_radius_um=d.get("cell_radius_um", 5.0),
            archetype_radius_um=dict(d.get("archetype_radius_um") or {}),
            archetype_radius_source=dict(d.get("archetype_radius_source") or {}),
            asynchronous_cell_cycle=d.get("asynchronous_cell_cycle", True),
            enable_ode=d.get("enable_ode", True),
            enable_ssa=d.get("enable_ssa", False),
            enable_mechanics=d.get("enable_mechanics", True),
            enable_diffusion=d.get("enable_diffusion", True),
            enable_cell_cycle=d.get("enable_cell_cycle", True),
            enable_immune=d.get("enable_immune", False),
            snapshot_interval_steps=d.get("snapshot_interval_steps", 100),
            max_viz_cells=d.get("max_viz_cells", 100_000),
            execution_mode=d.get("execution_mode", "local"),
            steady_interval=int(d.get("steady_interval", 1)),
            capillary_velocity_um_per_s=d.get("capillary_velocity_um_per_s"),
            capillary_inlet_po2_mmhg=float(
                d.get("capillary_inlet_po2_mmhg", 95.0)),
            seed=int(d.get("seed", 0)),
            max_runtime_hours=d.get("max_runtime_hours", 2.0),
            budget_usd=d.get("budget_usd", 80.0),
            disconnect_timeout_min=d.get("disconnect_timeout_min", 10),
        )
        # Parse fields
        if "fields" in d:
            config.fields = {
                name: DiffusionFieldConfig(**fc)
                for name, fc in d["fields"].items()
            }
        return config

    # ── Presets ─────────────────────────────────────────────────

    @classmethod
    def small_test(cls) -> TissueScaleConfig:
        """10K cells for local CPU testing."""
        return cls(
            n_cells=10_000,
            grid_shape=(100, 100, 100),
            tissue_size_um=(1000, 1000, 1000),
            n_gpus=8,  # Simulated partitions
            duration=1.0,
            snapshot_interval_steps=10,
            execution_mode="local",
        )

    @classmethod
    def medium_test(cls) -> TissueScaleConfig:
        """100K cells for single-GPU testing."""
        return cls(
            n_cells=100_000,
            grid_shape=(200, 200, 200),
            tissue_size_um=(2000, 2000, 2000),
            n_gpus=8,
            duration=4.0,
            execution_mode="local",
        )

    @classmethod
    def full_tissue(cls) -> TissueScaleConfig:
        """1M cells on 8x B200 (Lambda Labs)."""
        return cls(
            n_cells=1_000_000,
            grid_shape=(500, 500, 500),
            tissue_size_um=(5000, 5000, 5000),
            n_gpus=8,
            duration=24.0,
            execution_mode="remote",
            max_runtime_hours=2.0,
            budget_usd=80.0,
        )
