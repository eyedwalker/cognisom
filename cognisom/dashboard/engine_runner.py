"""Engine Runner - Bridge between the 9-module simulation engine and the dashboard.

Provides:
- Easy engine setup with configurable modules and parameters
- Per-step time-series data collection for plotting
- Cell/immune/vessel position snapshots for 3D visualization
- Event log capture for timeline views
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

import numpy as np

# Ensure project root is on path
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from cognisom.core import SimulationEngine, SimulationConfig, EventBus, EventTypes
from cognisom.modules import (
    MolecularModule, CellularModule, ImmuneModule,
    VascularModule, LymphaticModule, SpatialModule,
    EpigeneticModule, CircadianModule, MorphogenModule,
    EpigeneticModule, CircadianModule, CellMechanicsModule,
    ARSignalingModule,
    ODEModule, BNGLModule, HybridModule, SmoldynModule,
)


# ── What ended a cell ────────────────────────────────────────────────

#: Causes on a CELL_DIED event that are NOT deaths.
#:
#: ``CellularModule.depart_cell`` sends a LIVING cell that intravasated
#: out on CELL_DIED, because every module tracking that cell has to drop
#: it and that is the channel they all subscribe to. Its docstring warns
#: that any listener which starts to filter by cause must treat
#: 'intravasation' as a departure; ``deaths_by_cause`` is that listener.
#:
#: Kept here rather than imported from the module so that this file,
#: which is what the dashboard reads, states the contract it relies on.
#: A new departure cause must be added here as well, and the
#: reconciliation test will fail if it is not.
DEPARTURE_CAUSES = frozenset({"intravasation"})

#: The engine's cause words, in plain English, for display only.
#: An unlisted cause is shown as-is rather than dropped -- a mechanism
#: this table has not caught up with must still appear on the page.
DEATH_CAUSE_LABELS = {
    "hypoxia": "Starved of oxygen",
    "androgen_withdrawal": "Androgen withdrawal (the drug)",
    "immune_killed": "Killed by an immune cell",
    # The baseline loss every tumour runs: apoptosis, necrosis,
    # anoikis and shedding taken together as one rate, because the
    # measurement behind it (Steel's cell loss factor) does not
    # separate them either. See CANCER_CELL_LOSS_FACTOR.
    "cell_loss": "Lost to the tumour's own turnover",
    "unknown": "Cause not recorded",
}


# ── Scenario presets ─────────────────────────────────────────────────

#: Immune cells in the tissue slab, ~3% of its 2,040 cells.
SLAB_IMMUNE_TOTAL = 60


def _slab_immune(total: int = SLAB_IMMUNE_TOTAL) -> Dict[str, Any]:
    """The slab's infiltrate as prostate tumours carry it.

    T / NK / macrophage counts split by the TCGA PRAD CIBERSORT medians,
    and macrophages drawn M1 / M0 / M2 from the same cohort -- a
    population prior, labelled as one, not a patient measurement. See
    engine/py/immune/kill_calibration.py.
    """
    from cognisom.engine.py.immune.kill_calibration import (
        PRAD_MACROPHAGE_POLARIZATION, PRAD_SOURCE, split_immune)
    return {
        **split_immune(total),
        "macrophage_polarization_mix": dict(PRAD_MACROPHAGE_POLARIZATION),
        "macrophage_polarization_source": PRAD_SOURCE,
    }


SCENARIOS = {
    "Baseline": {
        # No module count here. A scenario sets per-module PARAMETERS; it
        # does not decide which modules run -- the caller's
        # `modules_enabled` does, and it replaces the defaults wholesale.
        # So "All 9 modules active" was a claim this table is in no
        # position to make, and on the 3D page it was rendered directly
        # above a dict that switched five of them off.
        "desc": "Normal tissue with a small tumor seed.",
        "cellular": {"n_normal_cells": 80, "n_cancer_cells": 10},
        "immune": {"n_t_cells": 12, "n_nk_cells": 8, "n_macrophages": 6},
        "vascular": {"n_capillaries": 8},
        "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.001},
    },
    "Aggressive Tumor": {
        "desc": "Fast-dividing tumor with reduced immune response.",
        "cellular": {
            "n_normal_cells": 60, "n_cancer_cells": 30,
            "division_time_cancer": 8.0,
        },
        "immune": {"n_t_cells": 6, "n_nk_cells": 4, "n_macrophages": 3},
        "vascular": {"n_capillaries": 6},
        "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.005},
    },
    "Immunotherapy": {
        "desc": "Anti-PD-1: checkpoint blockade on the T-cell loop and on "
                "macrophage phagocytosis, plus expanded infiltrate.",
        "cellular": {"n_normal_cells": 80, "n_cancer_cells": 15},
        "immune": {
            "n_t_cells": 30, "n_nk_cells": 15, "n_macrophages": 10,
            # Anti-PD-1 acts on the PD-1 axis, and `checkpoint_block` is
            # the knob that reaches it: tcell_kill's ICB-rescue term on
            # the T-cell branch, and the PD-1 "don't eat me" gate on
            # macrophages (Gordon 2017). The previous
            # `kill_probability: 0.95` was read by NK cells and
            # macrophages only, so the anti-PD-1 scenario raised innate
            # killing and left the T-cell closed loop -- the thing
            # anti-PD-1 actually targets -- completely untouched. No
            # preset in this file set checkpoint_block at all.
            "checkpoint_block": 1.0,
        },
        "vascular": {"n_capillaries": 8},
        "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.001},
    },
    "Hypoxia": {
        "desc": "Poor vasculature — tumor core becomes hypoxic quickly.",
        "cellular": {"n_normal_cells": 60, "n_cancer_cells": 20},
        "immune": {"n_t_cells": 10, "n_nk_cells": 6, "n_macrophages": 5},
        "vascular": {"n_capillaries": 3, "exchange_rate": 0.4},
        "lymphatic": {"n_vessels": 3, "metastasis_probability": 0.002},
    },
    "Metastasis Risk": {
        "desc": "Tumor near lymphatic vessels with elevated metastasis probability.",
        "cellular": {"n_normal_cells": 60, "n_cancer_cells": 25},
        "immune": {"n_t_cells": 8, "n_nk_cells": 5, "n_macrophages": 4},
        "vascular": {"n_capillaries": 6},
        # The ring is drawn through the tumour margin (the cluster sits
        # ~20 um from (100,100,50) with a ~17 um radius); with the
        # module's default 60-90 um ring the description above was false
        # and no 24 h run produced a metastasis. The rate is an ESTIMATE.
        "lymphatic": {"n_vessels": 6, "metastasis_probability": 0.01,
                      "ring_centre_um": (120.0, 120.0, 50.0),
                      "ring_inner_um": 10.0, "ring_outer_um": 60.0},
    },
    "Androgen Deprivation": {
        "desc": "Baseline tissue under castrate serum testosterone (6% of "
                "eugonadal, Page 2006). Tissue DHT settles near 25% of "
                "baseline, not 6%, because a fifth of it never came from "
                "the blood.",
        "cellular": {"n_normal_cells": 80, "n_cancer_cells": 10},
        "immune": {"n_t_cells": 12, "n_nk_cells": 8, "n_macrophages": 6},
        "vascular": {"n_capillaries": 8, "serum_total_testosterone_nM": 17.0 * 0.06},
        "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.001},
    },
    # The only preset that seeds a tissue VOLUME.
    #
    # Every preset above seeds a RING: CellularModule._seed_ring puts
    # each normal cell on a circle of radius 50 um about (100, 100, 50),
    # so the tissue is a bead necklace with a 100 um hole in it, and no
    # cell touches another in two of the three dimensions. That is
    # fine for the module-level dynamics those presets were calibrated
    # on -- and it is why every render of this engine has looked like a
    # circle of beads rather than tissue.
    #
    # TissueSlab seeds ~2,000 close-packed cells in a
    # 165 x 156 x 63 um slab with a solid 80-cell tumour nodule set
    # off-centre, immune cells spread through the stroma, and a
    # staggered capillary lattice dense enough that the slab is
    # genuinely perfused (measured over six seeds: every cell within
    # 16.2-19.7 um of a vessel, median 8.8-9.0 um, against the vascular
    # module's 25 um normoxic limit; 24 h at dt=0.05 gives 0 deaths and
    # 0 hypoxic cells).
    #
    # The geometry is NOT spelled out here. All three modules read
    # cognisom.modules.tissue_slab.SLAB_SPEC, so there is one source of
    # truth for where the tissue is; a copy in this dict would drift
    # from the vessel lattice and the only symptom would be a slab
    # whose outer cells silently suffocate. Override by passing a
    # matching 'slab' sub-dict to all three modules.
    "TissueSlab": {
        "desc": "A packed tissue slab (~2,000 cells) with an embedded "
                "tumour nodule, perfused by a capillary lattice. The "
                "other presets seed a ring 1 um thick; this one seeds a "
                "volume, which is what makes it renderable as tissue. "
                "Geometry: cognisom/modules/tissue_slab.py.",
        "cellular": {"seeding": "slab"},
        # 60 cells, ~3% of the population, which is the lymphocyte
        # fraction of normal stroma. Scaling the ring presets' 12/8/6 by
        # the 23x larger population would put 600 immune cells in the
        # slab and make the immune module's per-cell scan the cost of the
        # run. Split T/NK/macrophage 19/6/35 as prostate tumours are
        # (TCGA PRAD, see _slab_immune); it was 30/15/15, a quarter NK
        # where tumours have a tenth.
        "immune": {
            "seeding": "slab",
            **_slab_immune(),
        },
        "vascular": {"layout": "slab"},
        "lymphatic": {"n_vessels": 4, "metastasis_probability": 0.001},
    },
}


logger = logging.getLogger(__name__)


# ── Tissue layout ────────────────────────────────────────────────────

#: Accepted values for EngineRunner(tissue=...).
TISSUE_LAYOUTS = ("slab", "ring", "section")

#: Which clock cell division runs on. 'compressed' is the historical
#: default (cancer 12 h, normal 90 h); 'measured' is the labelling-index
#: turnover (cancer ~46 days, normal ~347 days).
CLOCKS = ("compressed", "measured")
_IMMUNE_KEYS = ("n_t_cells", "n_nk_cells", "n_macrophages")
#: The legacy Metastasis Risk ring was drawn through the margin of a
#: ~17 um tumour: inner radius 10 um (0.6 of it), outer 60 um (43 um
#: past it). The slab version keeps those proportions about the slab's
#: own, larger nodule.
_LYMPH_INNER_FRACTION = 0.6
_LYMPH_OUTER_REACH_UM = 43.0


def slab_variant(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """Re-express a ring preset on the close-packed tissue slab.

    Why
    ---
    Every preset but TissueSlab was written for the ring: about 90 cells
    on a circle 1 um thick with a 100 um hole in it. Copying those counts
    into a slab would carry the ring's worst artefact across. In the ring
    presets immune cells are 12.6-36.7% of ALL cells, against roughly 3%
    in the slab, so 13 immune cells against 30 cancer cells in a patch
    the width of a hair -- which is a large part of why every run ended
    with the tumour cleared.

    The rule
    --------
    One anchor, applied to every preset, so each keeps its character
    RELATIVE to Baseline rather than its toy-sized absolute numbers:

    * Tumour: Baseline's 10 ring cancer cells map to the slab spec's 80,
      so every preset's cancer count is scaled by the same factor. Normal
      cells fill the rest of the slab's 2,040 sites, so the tissue
      volume is the same in every preset.
    * Immune: Baseline's ring infiltrate maps to TissueSlab's 60 cells
      (about 3% of the slab) split as prostate tumours are, T/NK/
      macrophage 19/6/35 (TCGA PRAD). Each lineage of each preset is
      scaled by its own ratio to Baseline's -- so "reduced immune
      response" stays half of Baseline in every lineage, and
      Immunotherapy keeps its 2.5x T cells. The ring presets' own
      12/8/6-style mixes were 31% NK; prostate tumours carry ~10%.
      Macrophages are drawn M1/M0/M2 from the same cohort.
    * Vessels: the slab ignores n_capillaries and lays a lattice at a
      fixed pitch. Vessel density goes as 1/pitch^2, so a preset with
      fewer capillaries than Baseline gets a proportionally wider pitch.
      The override is passed to all three modules that read the slab
      spec, because they must agree on where the tissue is.
    * Lymphatics: a hand-placed lymphatic ring is re-centred on the
      slab's tumour nodule, keeping its proportions to the tumour.

    Every other key of every module (division times, checkpoint blockade,
    exchange rate, serum testosterone, ...) passes through unchanged.
    A preset that already seeds the slab is returned as it is.
    """
    import copy

    from cognisom.modules.tissue_slab import (
        DEFAULT_VESSEL_PITCH_UM, SLAB_SPEC, rng_from, seed_slab, slab_spec,
    )

    if scenario.get("cellular", {}).get("seeding") == "slab":
        return copy.deepcopy(scenario)

    base = SCENARIOS["Baseline"]
    ring_cancer_0 = base["cellular"]["n_cancer_cells"]
    ring_capillaries_0 = base["vascular"]["n_capillaries"]
    slab_sites = SLAB_SPEC["n_normal"] + SLAB_SPEC["n_cancer"]

    out = copy.deepcopy(scenario)

    cellular = out.setdefault("cellular", {})
    ring_cancer = cellular.get("n_cancer_cells", ring_cancer_0)
    n_cancer = int(round(SLAB_SPEC["n_cancer"] * ring_cancer / ring_cancer_0))
    cellular["n_cancer_cells"] = n_cancer
    cellular["n_normal_cells"] = slab_sites - n_cancer
    cellular["seeding"] = "slab"

    immune = out.setdefault("immune", {})
    slab_base = _slab_immune()
    for key in _IMMUNE_KEYS:
        if key in immune and immune[key]:
            ratio = immune[key] / base["immune"][key]
            immune[key] = max(1, int(round(slab_base[key] * ratio)))
    for key in ("macrophage_polarization_mix", "macrophage_polarization_source"):
        immune.setdefault(key, slab_base[key])
    immune["seeding"] = "slab"

    vascular = out.setdefault("vascular", {})
    vascular["layout"] = "slab"
    slab_overrides: Dict[str, Any] = {}
    capillaries = vascular.get("n_capillaries", ring_capillaries_0)
    if capillaries and capillaries != ring_capillaries_0:
        slab_overrides["vessel_pitch"] = round(
            DEFAULT_VESSEL_PITCH_UM * (ring_capillaries_0 / capillaries) ** 0.5, 1)
    if slab_overrides:
        for module in ("cellular", "vascular", "immune"):
            out[module]["slab"] = dict(slab_overrides)

    lymphatic = out.get("lymphatic", {})
    if "ring_centre_um" in lymphatic:
        spec = slab_spec(**slab_overrides)
        layout = seed_slab(
            cellular["n_normal_cells"], n_cancer,
            spacing=spec["spacing"], layers=spec["layers"],
            center=spec["center"], nodule_offset=spec["nodule_offset"],
            jitter=spec["jitter"], rng=rng_from(spec["seed"]))
        radius = float(layout["nodule_radius"])
        lymphatic["ring_centre_um"] = tuple(
            float(v) for v in layout["nodule_center"])
        lymphatic["ring_inner_um"] = round(_LYMPH_INNER_FRACTION * radius, 1)
        lymphatic["ring_outer_um"] = round(radius + _LYMPH_OUTER_REACH_UM, 1)

    return out


def section_variant(
    scenario: Dict[str, Any],
    section: Optional[Dict[str, Any]] = None,
    population: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Re-express a preset on the measured tissue SECTION layout.

    ``section`` is an extra geometry override, merged on top of whatever
    the preset carries, and it exists so that a CALLER'S geometry is
    visible here rather than only after the fact. The spatial grid is
    computed in this function from the realised layout, so a window or
    spacing that arrives later -- as an ``overrides`` entry on
    :class:`EngineRunner`, applied after the variant is built -- would
    resize the tissue and leave the fields covering the OLD box, putting
    the outermost cells outside the grid. For the Krogh supply route
    that is silent; the box simply ends. Threading the override through
    here keeps the one invariant this function exists to hold: the
    fields cover the tissue.

    Built on :func:`slab_variant` rather than beside it. Every
    rescaling the slab variant performs -- the tumour anchor, the
    per-lineage immune mapping, the vessel-pitch compensation -- is a
    statement about POPULATION, and the section carries the slab's
    population exactly (``SECTION_SPEC`` and ``SLAB_SPEC`` both hold
    1,960 + 80). Duplicating that arithmetic here would create two
    copies to drift; deriving the section from the slab guarantees the
    two layouts stay population-matched, which is the property that
    makes a difference between them a difference in ARRANGEMENT rather
    than in how much tissue there is.

    What this changes on top of it:

    * the three modules' layout keys, so cellular seeds the section,
      vascular perfuses its box and immune scatters inside it;
    * any ``slab`` override sub-dict becomes a ``section`` one, since
      the key names (``vessel_pitch`` and friends) are shared but the
      spec they are validated against is not;
    * the lymphatic ring, which is re-centred on the SECTION's nodule.
      The slab variant computed it from ``seed_slab``, and the two
      layouts put their nodules in different places, so carrying that
      value across would ring a tumour that is not there.
    * the spatial grid, because a section's domain is neither the
      slab's nor a constant -- it depends on the population. Left
      unset, the fields would cover the first 200 um of a 260 um
      window and silently exclude every cell beyond it.
    """
    import copy

    from cognisom.modules.tissue_section import (
        rng_from, section_grid, section_spec, seed_section,
    )

    out = slab_variant(scenario)

    cellular = out.setdefault("cellular", {})
    if population:
        cellular.update(population)
    cellular["seeding"] = "section"
    out.setdefault("immune", {})["seeding"] = "section"
    out.setdefault("vascular", {})["layout"] = "section"

    overrides: Dict[str, Any] = {}
    for module in ("cellular", "vascular", "immune"):
        carried = out.get(module, {}).pop("slab", None)
        if carried:
            overrides = dict(carried)
    if section:
        overrides.update(section)
    if overrides:
        for module in ("cellular", "vascular", "immune"):
            out[module]["section"] = dict(overrides)

    spec = section_spec(**overrides)
    n_cancer = int(cellular.get("n_cancer_cells", spec["n_cancer"]))
    n_normal = int(cellular.get("n_normal_cells", spec["n_normal"]))

    layout = seed_section(
        n_normal, n_cancer,
        section=spec["section"], window=spec["window"],
        bin_um=spec["bin_um"], spacing=spec["spacing"],
        jitter=spec["jitter"], center=spec["center"],
        nodule_offset=spec["nodule_offset"], rng=rng_from(spec["seed"]),
    )
    out.setdefault("spatial", {}).update(section_grid(layout["domain"]))

    if population:
        # The vessel lattice is sized from the same box as the cells and
        # the grid -- section_bounds(n_normal, n_cancer, ...) -- but the
        # vascular module reads that population out of its OWN `section`
        # sub-dict, which until now carried geometry only. The cellular
        # module overrides the spec from n_normal_cells/n_cancer_cells
        # (cellular_module.py:1055-1058) and the grid is sized from
        # layout['domain'] just above, so cells and grid both grew with
        # the population while the lattice stayed at SECTION_SPEC's
        # default 1960 + 80. Measured: a 10,000-cell run seeded a
        # 240 x 241 x 299 um section and perfused it with the 35
        # capillaries of a 57 um-deep box, leaving the median cell 88 um
        # from a vessel and 63.7% of cells past the 50 um lethal corner,
        # beyond which vascular_module.py:766 skips exchange entirely --
        # so most of the tissue received no oxygen at all. With the
        # population passed through it is 184 capillaries, a 15.5 um
        # worst case and nothing past 25 um.
        #
        # Keyed on `population` so that a shipped preset -- which passes
        # none -- is bit-identical: the default run's lattice is still
        # built from the spec, not from its realised 1958 + 82.
        for module in ("cellular", "vascular", "immune"):
            out.setdefault(module, {}).setdefault("section", {}).update(
                {"n_normal": n_normal, "n_cancer": n_cancer})

    lymphatic = out.get("lymphatic", {})
    if "ring_centre_um" in lymphatic:
        radius = float(layout["nodule_radius"])
        lymphatic["ring_centre_um"] = tuple(
            float(v) for v in layout["nodule_center"])
        lymphatic["ring_inner_um"] = round(_LYMPH_INNER_FRACTION * radius, 1)
        lymphatic["ring_outer_um"] = round(radius + _LYMPH_OUTER_REACH_UM, 1)

    return out


# ── Data collection ──────────────────────────────────────────────────


#: BLAS threads the engine runs on. The engine's arrays are small, so a
#: thread per core only contends: measured 2026-11-10 on the demo's own
#: run (section, 8 h, Immunotherapy, 18 cores), one thread gave the SAME
#: time series bit for bit in 32.6 s against 38.8 s, on 71 s of CPU
#: against 619 s. Four threads were no faster than one. Re-measure, do
#: not re-pin. ``COGNISOM_ENGINE_BLAS_THREADS=0`` leaves the pool alone.
ENGINE_BLAS_THREADS_ENV = "COGNISOM_ENGINE_BLAS_THREADS"
ENGINE_BLAS_THREADS_DEFAULT = 1


def engine_blas_threads():
    """Context manager: cap BLAS for the length of a run, then restore.

    Scoped to the run rather than set process-wide, because the same
    process also does work (the predictor, large solves) that this
    measurement says nothing about.
    """
    import contextlib
    import os

    raw = os.environ.get(ENGINE_BLAS_THREADS_ENV, "")
    try:
        n = int(raw) if raw.strip() else ENGINE_BLAS_THREADS_DEFAULT
    except ValueError:
        raise ValueError(
            f"{ENGINE_BLAS_THREADS_ENV}={raw!r} is not a whole number")
    if n <= 0:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        log.warning(
            "threadpoolctl is not installed, so the engine runs on the "
            "BLAS default (a thread per core); results are unaffected, "
            "the run is slower")
        return contextlib.nullcontext()
    return threadpool_limits(limits=n, user_api="blas")


@dataclass
class SimulationSnapshot:
    """One time-point of simulation data (for time-series plots)."""
    time: float = 0.0
    step: int = 0

    # Cellular
    n_cells: int = 0
    n_cancer: int = 0
    n_normal: int = 0
    total_divisions: int = 0
    total_deaths: int = 0
    total_transformations: int = 0
    avg_oxygen: float = 0.0
    avg_glucose: float = 0.0
    avg_dht_nM: float = 0.0
    avg_psa: float = 0.0
    psa_total: float = 0.0
    psa_cancer_total: float = 0.0
    # Serum PSA as a fold change from the run's start: the tumour total
    # passed through blood clearance (pharmacology.serum_marker). This
    # is the quantity clinical PSA criteria are defined on.
    serum_psa_relative: float = 0.0
    # A subclonal mutation (EngineRunner(clonal_fractions=...)): live
    # cancer cells that carry it and that do not. Their ratio moving
    # under a drug IS selection; both stay 0 when no subclone was given.
    n_subclone_carriers: int = 0
    n_subclone_others: int = 0
    # Heritable immune escape. The ratio n_escaped / n_cancer rising over
    # a run IS the selection signal -- recording only the end state would
    # make selection and mutation supply indistinguishable.
    #
    # THERE ARE TWO WAYS OUT OF THE T-CELL LOOP and both are recorded,
    # because n_mhc1_lost on its own is the one cellular_module's own
    # docstring calls misleading. n_mhc1_lost counts cells below
    # _recognize's 0.05 surface floor; n_escaped_without_display counts
    # escaped cells displaying NOTHING, which _recognize also rejects
    # whatever their surface level is. Measured on the default panel
    # with the real MHCflurry predictor, the second is the DOMINANT
    # form: KRAS G12D binds HLA-A*02:01 and nothing else, so 2 of 12
    # founders seeded with HLA LOH displayed nothing while
    # n_mhc1_lost was 0. n_tcell_invisible is their sum, which is the
    # number to plot if only one is plotted.
    n_escaped: int = 0
    mean_mhc1: float = 0.0
    n_mhc1_lost: int = 0
    n_escaped_without_display: int = 0
    n_tcell_invisible: int = 0

    # Immune
    n_immune: int = 0
    n_activated: int = 0
    n_t_cells: int = 0
    n_nk_cells: int = 0
    n_macrophages: int = 0
    total_kills: int = 0

    # Vascular
    avg_cell_O2: float = 0.0
    avg_cell_glucose: float = 0.0
    hypoxic_regions: int = 0

    # Lymphatic
    total_metastases: int = 0
    immune_in_vessels: int = 0
    cancer_in_vessels: int = 0

    # Epigenetic
    avg_methylation: float = 0.0
    silenced_genes: int = 0

    # Circadian
    master_phase: float = 0.0
    synchrony: float = 0.0

    # Morphogen: the secreted chemokine field
    chemokine_max: float = 0.0
    n_secreting: int = 0


@dataclass
class CellSnapshot:
    """Snapshot of all cell & immune positions for 3D viz."""
    #: Simulation time this snapshot was taken at, in hours.
    time: float = 0.0
    cell_positions: np.ndarray = None   # (N, 3)
    cell_types: list = field(default_factory=list)         # 'normal' | 'cancer'
    cell_phases: list = field(default_factory=list)        # 'G1'/'S'/'G2'/'M'
    cell_oxygen: list = field(default_factory=list)
    cell_mhc1: list = field(default_factory=list)
    cell_ids: list = field(default_factory=list)
    #: Per cell, whether it carries the subclonal mutation -- only filled
    #: when the run has one (EngineRunner(clonal_fractions=...)), so a
    #: recording can show WHERE the resistant cells are, not just how
    #: many. Empty for every other run.
    cell_subclone: list = field(default_factory=list)
    # Metabolic and age state. These live on CellState and were simply
    # not being recorded, which is why the frame-by-frame inspector
    # fabricated them instead of reading a run.
    cell_glucose: list = field(default_factory=list)
    cell_atp: list = field(default_factory=list)
    cell_age: list = field(default_factory=list)
    #: Tissue dihydrotestosterone at each cell, nM, in cell_ids order.
    #: Set from the testosterone field, so it varies with distance from a
    #: capillary, and it is the quantity castration and enzalutamide act
    #: on. EMPTY when no cell had an androgen signal reaching it -- the
    #: AR module off, or the testosterone field absent -- because
    #: `dht_nM` then holds its birth default on every cell and a flat
    #: constant drawn as a per-cell measurement is worse than no channel
    #: at all. Checked against `testosterone_nM`, which is what
    #: `_update_androgen` itself gates on.
    cell_dht_nM: list = field(default_factory=list)
    #: Whether each cell's fate actually depends on that androgen signal.
    #: Without it a DHT map says nothing about outcome: a cell that is
    #: not ar_dependent can sit at zero DHT and divide regardless.
    cell_ar_dependent: list = field(default_factory=list)

    immune_positions: np.ndarray = None  # (M, 3)
    immune_types: list = field(default_factory=list)       # 'T_cell' | 'NK_cell' | 'macrophage'
    immune_activated: list = field(default_factory=list)
    # Immune identity, which was recorded only as row order. Row order is
    # not an identity: the snapshot keeps the cells with in_blood False,
    # so one cell entering a vessel renumbers every row after it and an
    # animation built on row order teleports the infiltrate between
    # frames. ImmuneModule has had cell_id on every cell all along.
    immune_ids: list = field(default_factory=list)
    # M1/M2 polarization per immune cell, in immune_ids order:
    # ImmuneCell.polarization in [-1, +1] (-1 = M1, +1 = M2), and 0.0 for
    # every non-macrophage. Recorded so the run exporter can draw an M1
    # and an M2 macrophage as the two library entities they are, on the
    # frame a cell crosses the +/-0.3 label cutoff, rather than one shape
    # for the whole lineage for the whole run. Macrophages are seeded
    # per cell as M1 / M0 / M2 from a cohort mix, so a Baseline run has
    # all three from frame 0.
    immune_polarization: list = field(default_factory=list)

    capillary_starts: list = field(default_factory=list)   # list of (x,y,z)
    capillary_ends: list = field(default_factory=list)

    lymph_starts: list = field(default_factory=list)
    lymph_ends: list = field(default_factory=list)


# ── Runner ───────────────────────────────────────────────────────────

class EngineRunner:
    """Thin wrapper that sets up, runs, and collects data from the real engine."""

    def __init__(
        self,
        dt: float = 0.05,
        duration: float = 6.0,
        scenario: str = "Baseline",
        modules_enabled: Optional[Dict[str, bool]] = None,
        overrides: Optional[Dict[str, Dict]] = None,
        record_interval: int = 10,
        snapshot_interval_hours: Optional[float] = 0.1,
        tissue: str = "section",
        patient: Optional[Any] = None,
        drugs: Optional[Any] = None,
        clonal_fractions: Optional[Dict[str, float]] = None,
        clock: str = "compressed",
        tumour_fraction: Optional[float] = None,
    ):
        if clock not in CLOCKS:
            raise ValueError(f"clock must be one of {CLOCKS}, not {clock!r}")
        if tumour_fraction is not None and not 0.0 < tumour_fraction < 1.0:
            raise ValueError(
                "tumour_fraction is the share of tissue cells that are "
                f"cancer and must be between 0 and 1, not {tumour_fraction!r}")
        if tissue not in TISSUE_LAYOUTS:
            raise ValueError(
                f"tissue must be one of {TISSUE_LAYOUTS}, not {tissue!r}")
        self.dt = dt
        self.duration = duration
        self.scenario_name = scenario
        #: 'section' (default since 2026-11-07): every preset runs on a
        #: volume whose OCCUPANCY comes from a measured human prostate
        #: section, so glands pack and lumens stay empty. Real prostate
        #: fills ~60% of a close packing; each cell gets ~5.0 neighbours.
        #: See section_variant and cognisom/modules/tissue_section.py.
        #:
        #: 'slab': the same population filling EVERY site of a close-packed
        #: lattice, which over-connects each cell by about 1.6x (7.8
        #: neighbours). Kept, by name, because the longest-running pinned
        #: outcomes were measured on it -- those tests pass tissue="slab"
        #: explicitly, which is why flipping this default moved none of
        #: them. See slab_variant.
        #:
        #: 'ring': the legacy 90-cell bead necklace the module dynamics
        #: were first calibrated on, kept so the tests that pin that
        #: calibration can still say what they pin.
        self.tissue = tissue
        #: What the patient contributed, or None. Before this parameter
        #: existed every cancer cell carried KRAS_G12D on a generic HLA
        #: panel whoever the patient was. See patient_engine.
        self.patient_inputs = None
        #: Filled by build(): which displayed peptides the T cells were
        #: given clones for, and when none were, why. Inert while
        #: tcr_specificity is 'hash' -- see
        #: ImmuneModule.target_the_displayed_peptides.
        self.targeting_report = None
        #: Filled by build(): which of the patient's mutations reached the
        #: cancer cells' MHC-I, and which bound nothing on their alleles.
        self.presentation_report: Optional[Dict[str, Any]] = None
        self.record_interval = record_interval  # record snapshot every N steps

        # Cell snapshots keep their own clock, in SIMULATED HOURS, because
        # they are the frames of an animation and `record_interval` is the
        # cadence of a time-series plot. They were the same line of code,
        # so a caller that wanted coarse plots (record_interval=20, the
        # spatial-coupling fixture) also threw the animation away: 25
        # frames for a 24 h run. The default 0.1 h gives 241 frames over
        # 24 h -- ten seconds at 24 fps -- and 17,000 fewer than one per
        # step. None or 0 records every step, which is that 17,000.
        self.snapshot_interval_hours = snapshot_interval_hours
        self._next_snapshot_time: Optional[float] = None
        self._snapshot_origin: float = 0.0
        self._n_snapshots_taken: int = 0

        # Merge scenario defaults with any user overrides
        scenario_cfg = SCENARIOS.get(scenario, SCENARIOS["Baseline"])
        if tissue == "slab":
            scenario_cfg = slab_variant(scenario_cfg)
        elif tissue == "section":
            # Geometry the caller is about to override has to be known
            # BEFORE the grid is sized from it -- see section_variant.
            # Only the geometry sub-dict is pulled forward; everything
            # else in `overrides` still applies in its usual place.
            carried: Dict[str, Any] = {}
            for _mod in ("cellular", "vascular", "immune"):
                _got = (overrides or {}).get(_mod, {}).get("section")
                if _got:
                    carried.update(_got)
            # The POPULATION sizes the grid too, and for the same
            # reason: a section's depth is derived from how many cells
            # it has to hold at the measured density. An override that
            # asks for three times the cells needs three times the
            # layers, and a grid still cut for the preset's population
            # would stop above them.
            _pop = {k: v for k, v in (overrides or {}).get(
                        "cellular", {}).items()
                    if k in ("n_normal_cells", "n_cancer_cells")}
            scenario_cfg = section_variant(scenario_cfg,
                                           section=carried or None,
                                           population=_pop or None)
        self.module_configs = {
            "cellular": dict(scenario_cfg.get("cellular", {})),
            "immune": dict(scenario_cfg.get("immune", {})),
            "vascular": dict(scenario_cfg.get("vascular", {})),
            "lymphatic": dict(scenario_cfg.get("lymphatic", {})),
            "molecular": {},
            # Read from the scenario, not hardcoded empty: the section
            # layout has to size the diffusion grid to its own domain,
            # which depends on the population. No ring or slab preset
            # sets this key, so they are unaffected.
            "spatial": dict(scenario_cfg.get("spatial", {})),
            "epigenetic": {},
            "circadian": {},
            "morphogen": {},
            "cell_mechanics": {},
            "ar_signaling": {},
        }
        # How much of the tissue is tumour. The presets seed a nodule of
        # about 4% of the cells inside normal tissue, and size the
        # infiltrate for the WHOLE tissue -- so 60 immune cells converge
        # on 80 cancer cells, near one effector per target, and clear the
        # tumour in a day or two whatever else is true. Measured on the
        # demo patient (section, real clock, NK limit on): cleared by
        # hour 48 at the preset's 4%; 1,500 -> 1,315 over a WEEK with the
        # tumour at 74% of the tissue. A biopsy of a tumour is mostly
        # tumour, so a run that stands for one should say how much.
        # The total population is kept, so the tissue box, the vessels and
        # the infiltrate are exactly the preset's.
        #: Share of tissue cells that are cancer, or None for the preset's.
        self.tumour_fraction = tumour_fraction
        if tumour_fraction is not None:
            cells = self.module_configs["cellular"]
            total = int(cells["n_normal_cells"]) + int(cells["n_cancer_cells"])
            n_cancer = min(total - 1, max(1, int(round(total * tumour_fraction))))
            cells["n_cancer_cells"] = n_cancer
            cells["n_normal_cells"] = total - n_cancer
        # Which clock growth runs on; see MEASURED_DIVISION_HOURS.
        #: 'compressed' (the default every preset was pinned on) or
        #: 'measured'.
        self.clock = clock
        if clock == "measured":
            from cognisom.modules.cellular_module import MEASURED_DIVISION_HOURS
            self.module_configs["cellular"].update(
                division_time_normal=MEASURED_DIVISION_HOURS['normal'],
                division_time_cancer=MEASURED_DIVISION_HOURS['cancer'])
        # The patient goes in after the preset and before the caller's
        # overrides, so an explicit override still wins.
        if patient is not None:
            from cognisom.dashboard.patient_engine import engine_inputs
            self.patient_inputs = engine_inputs(patient)
            for mod, params in self.patient_inputs.module_configs().items():
                self.module_configs[mod].update(params)
        # Which of the patient's mutations are in only part of the tumour
        # (label -> fraction of founding cancer cells). The cellular
        # module validates the labels against the patient's own.
        #: label -> founding fraction, or {} when every cell is alike.
        self.clonal_fractions: Dict[str, float] = dict(clonal_fractions or {})
        if self.clonal_fractions:
            if patient is None:
                raise ValueError(
                    "clonal_fractions describes a patient's mutations, and "
                    "no patient was given")
            self.module_configs["cellular"]["clonal_fractions"] = dict(
                self.clonal_fractions)
        # The treatment goes in after the patient, because what a drug does
        # can depend on the patient's receptor (enzalutamide is an AGONIST
        # on AR F876L/F877L), and before the caller's overrides. Before
        # this parameter existed the only route to ParameterBridge's drug
        # mapping was from_scenario, which takes no patient -- so the
        # patient-specific drug response could not run on a patient.
        #: What the drugs resolved to, or None. See workflow/treatment.py.
        self.treatment = None
        if drugs:
            from cognisom.workflow.treatment import resolve_treatment
            self.treatment = resolve_treatment(
                drugs, patient=patient,
                clonal_fractions=self.clonal_fractions or None)
            for mod, params in self.treatment.module_configs.items():
                if mod in self.module_configs:
                    params = self._drug_never_speeds_division(mod, params)
                    self.module_configs[mod].update(params)
                else:
                    # e.g. the bridge's 'ode' config: no preset registers
                    # that module. Said, not swallowed.
                    self.treatment.unapplied_modules.append(mod)
            if self.treatment.unapplied_modules:
                log.warning(
                    "treatment %s configures %s, which this runner does "
                    "not carry; those parameters are not applied",
                    self.treatment.drugs, self.treatment.unapplied_modules)
        if overrides:
            # Keyed by MODULE, so the values are per-module dicts. An
            # unknown key is a mistake and not a preset that lacks the
            # module: module_configs above is a fixed dict holding every
            # module name whatever the scenario, so the treatment path's
            # "said, not swallowed" case (the bridge's 'ode', a module no
            # preset registers) cannot arise here. Silently dropping it
            # cost a whole measurement on 2026-12-23: a flat
            # overrides={'cancer_cell_loss_factor': 0.0} was read as a
            # module named 'cancer_cell_loss_factor', changed nothing,
            # and reported the arm with the term and the arm without it
            # as IDENTICAL -- which reads exactly like "this parameter
            # does not matter".
            unknown = [mod for mod in overrides
                       if mod not in self.module_configs]
            if unknown:
                raise ValueError(
                    f"overrides is keyed by MODULE, and {unknown!r} "
                    f"names no module of this runner. Valid keys: "
                    f"{sorted(self.module_configs)}. A parameter goes "
                    f"INSIDE its module's dict -- to set a cellular "
                    f"parameter write "
                    f"overrides={{'cellular': {{'<param>': <value>}}}}, "
                    f"not overrides={{'<param>': <value>}}.")
            for mod, params in overrides.items():
                self.module_configs[mod].update(params)

        # Which modules to enable (all by default)
        self.modules_enabled = modules_enabled or {
            "cellular": True,
            "immune": True,
            "vascular": True,
            "lymphatic": True,
            "molecular": True,
            "spatial": True,
            "epigenetic": True,
            "circadian": True,
            "morphogen": True,
            # Opt-in: contact and adhesion between tissue cells, with
            # stiffnesses nothing in the library backs. On by default
            # it would move every cell in every preset on a guess.
            "cell_mechanics": False,
            # The consumer of the testosterone signal: the library-sourced
            # AR/PSA pathway in every cell at that cell's tissue DHT.
            # ~2 ms per step for 100 cells, so on by default.
            "ar_signaling": True,
        }

        # Collected data
        self.history: List[SimulationSnapshot] = []
        self.cell_snapshots: List[CellSnapshot] = []
        self.event_log: List[dict] = []
        #: Every event with the position it carried, for the scrubbable
        #: USD export (visualization.run_usd.write_run). Attached in build().
        self.recorder = None

        # Engine reference (populated on build)
        self.engine: Optional[SimulationEngine] = None

    # ── Alternative constructor ────────────────────────────────────

    @classmethod
    def from_scenario(
        cls,
        scenario,
        store,
        modules_enabled: Optional[Dict[str, bool]] = None,
        record_interval: int = 10,
    ) -> "EngineRunner":
        """Create an EngineRunner from a SimulationScenario entity.

        Uses ParameterBridge to resolve scenario's parameter_set_ids,
        gene_ids, and drug_ids into concrete module configs.

        Args:
            scenario: A SimulationScenario entity from EntityStore.
            store: EntityStore instance for entity lookups.
            modules_enabled: Which modules to enable (auto-inferred if None).
            record_interval: How often to record snapshots.

        Returns:
            Configured EngineRunner ready for .build() and .run().
        """
        from cognisom.workflow.parameter_bridge import ParameterBridge

        bridge = ParameterBridge(store)
        resolved = bridge.resolve_scenario(scenario)

        if modules_enabled is None:
            modules_enabled = bridge.infer_enabled_modules(scenario, resolved)

        return cls(
            dt=scenario.time_step_hours,
            duration=scenario.duration_hours,
            scenario="Baseline",  # base preset; resolved params override
            modules_enabled=modules_enabled,
            overrides=resolved,
            record_interval=record_interval,
        )

    # ── Setup ────────────────────────────────────────────────────────

    def build(self):
        """Instantiate engine, register and link modules."""
        import io
        from contextlib import redirect_stdout

        # Suppress the engine's print() output during build
        buf = io.StringIO()
        with redirect_stdout(buf):
            config = SimulationConfig(dt=self.dt, duration=self.duration)
            self.engine = SimulationEngine(config)

            # Register enabled modules
            module_classes = {
                "molecular": MolecularModule,
                "cellular": CellularModule,
                "immune": ImmuneModule,
                "vascular": VascularModule,
                "lymphatic": LymphaticModule,
                "spatial": SpatialModule,
                "epigenetic": EpigeneticModule,
                "circadian": CircadianModule,
                "morphogen": MorphogenModule,
                "cell_mechanics": CellMechanicsModule,
                "ar_signaling": ARSignalingModule,
                # Solver modules. ParameterBridge.infer_enabled_modules
                # turns these on and MODULE_PARAM_SCHEMA declares their
                # parameters, but they were absent here, so every config
                # the bridge produced for them was discarded without a
                # word.
                "ode": ODEModule,
                "bngl": BNGLModule,
                "hybrid": HybridModule,
                "smoldyn": SmoldynModule,
            }

            # A module that is asked for but cannot be registered is a
            # silent no-op, which is exactly how the solver modules went
            # unnoticed. Surface it instead.
            unknown = [
                name for name, on in self.modules_enabled.items()
                if on and name not in module_classes
            ]
            if unknown:
                log.warning(
                    "modules_enabled requests %s, which EngineRunner "
                    "cannot register; their configs will be ignored. "
                    "Known modules: %s",
                    sorted(unknown), sorted(module_classes),
                )

            for name, cls in module_classes.items():
                if self.modules_enabled.get(name, False):
                    self.engine.register_module(name, cls, self.module_configs.get(name, {}))

            # Initialize
            self.engine.initialize()

            # Link modules
            self._link_modules()

            # The patient's mutations need the molecular module's
            # reference proteins, so they are presented only once linked.
            cellular = self.engine.modules.get("cellular")
            if self.patient_inputs is not None and cellular is not None:
                self.presentation_report = cellular.present_patient_mutations()

            # ... and the peptides it just put on those cells reach the
            # T cells. The repertoire is built during initialize(), which
            # runs BEFORE presentation, so the targets cannot be known at
            # construction time -- which is how tcell_target_peptides came
            # to be a config key nothing outside immune_module ever set.
            # assign_cognate draws nothing, so this moves no random
            # stream and cannot shift a later event in the run.
            immune_mod = self.engine.modules.get("immune")
            if immune_mod is not None and cellular is not None:
                self.targeting_report = immune_mod.target_the_displayed_peptides()

        # Subscribe to events we want to capture
        self._subscribe_events()
        from cognisom.visualization.interaction_recorder import InteractionRecorder
        if self.recorder is not None:
            try:
                self.recorder.detach()
            except Exception:                        # noqa: BLE001
                pass
        self.recorder = InteractionRecorder.for_engine(self.engine)

    def _link_modules(self):
        """Wire inter-module dependencies."""
        mods = self.engine.modules

        cellular = mods.get("cellular")
        immune = mods.get("immune")
        vascular = mods.get("vascular")
        lymphatic = mods.get("lymphatic")
        molecular = mods.get("molecular")
        epigenetic = mods.get("epigenetic")
        circadian = mods.get("circadian")
        morphogen = mods.get("morphogen")
        spatial = mods.get("spatial")
        mechanics = mods.get("cell_mechanics")
        ar_signaling = mods.get("ar_signaling")

        # The closed loop's first link, and the one that was missing.
        #
        # cellular._present_mutation_peptides returns early when
        # molecular_module is None, so without this no cancer cell ever
        # carries mhc1_displayed_peptides -- and immune_module._recognize
        # returns False for every T cell on every call, at every duration.
        # The platform's headline capability (mutation -> peptide -> MHC ->
        # TCR -> kill) was unreachable from the dashboard because of one
        # absent wire, while the closed-loop test passed because it does
        # this linking by hand.
        if cellular and molecular:
            cellular.set_molecular_module(molecular)

        if immune and cellular:
            immune.set_cellular_module(cellular)
        if vascular and cellular:
            vascular.set_cellular_module(cellular)
        if vascular and spatial:
            # Only OXYGEN_FROM_FIELD reads it, and that mode RAISES
            # rather than falling back if the link is missing, so a run
            # that asks for the field and does not enable the spatial
            # module fails loudly instead of silently getting the Krogh
            # distribution under the field mode's name.
            vascular.set_spatial_module(spatial)
        if lymphatic and cellular:
            lymphatic.set_cellular_module(cellular)
        if lymphatic and immune:
            lymphatic.set_immune_module(immune)
        if cellular and circadian:
            # The clock gates division (Matsuo 2003). Without this link
            # the circadian module computed phases, counted peaks and
            # troughs for the dashboard, and its three rhythmic outputs
            # -- can_divide, the metabolic and immune modifiers -- had no
            # caller anywhere. Only the division gate is wired: its
            # mechanism is sourced. The two modifiers are unsourced
            # magnitudes and stay documented hooks.
            cellular.set_circadian_module(circadian)
        if morphogen and cellular:
            # MorphogenModule keeps only a copy of each cell's birth
            # position, so without this it senses the gradient at the
            # birthplace for the whole run and never tracks a daughter.
            morphogen.set_cellular_module(cellular)
        if ar_signaling and cellular:
            ar_signaling.set_cellular_module(cellular)
            cellular.set_ar_module(ar_signaling)
        if ar_signaling and vascular:
            # Only used when a run limits drug penetration; without this
            # link the AR module has no geometry and exposure is uniform.
            ar_signaling.set_vascular_module(vascular)
        if mechanics and cellular:
            mechanics.set_cellular_module(cellular)
            if spatial:
                mechanics.set_spatial_module(spatial)
        if morphogen and spatial:
            # The secretion side of the chemokine field. Without this
            # the cytokine field has no source -- it was 'driven by
            # nobody', identically zero, skipped as idle every update.
            morphogen.set_spatial_module(spatial)
        if immune and spatial:
            # The consumer: patrol biases its random walk up the field.
            immune.set_spatial_module(spatial)
        if spatial and cellular:
            # SpatialModule was registered and enabled by default, so it
            # allocated three fields and diffused them 240 times per 24 h
            # run -- but add_source/add_sink had no callers anywhere
            # outside spatial_module's own __main__, so all three fields
            # stayed identically zero and the under-diffusion warning
            # fired 720 times describing the transport of nothing.
            # Cells are the sinks.
            spatial.set_cellular_module(cellular)
            if immune is not None and hasattr(spatial, "set_immune_module"):
                spatial.set_immune_module(immune)
        if spatial and vascular:
            # Capillaries are the sources, held at the plasma level they
            # carry (Krogh-Erlang vessel wall). This does NOT replace
            # VascularModule's own exchange with the cells: see the
            # measurement in SpatialField.thiele_modulus -- at real O2
            # diffusivity this tissue extent is not diffusion-limited, so
            # a field-sourced cell O2 would sit at the arterial level
            # everywhere and no preset could produce hypoxia.
            spatial.set_vascular_module(vascular)

        # Register cells in supporting modules
        if cellular:
            for cell_id, cell in cellular.cells.items():
                if molecular:
                    molecular.add_cell(cell_id)
                    # Realise the driver the cell is already labelled with.
                    #
                    # Cancer cells are seeded carrying e.g. ['KRAS_G12D'], but
                    # that label is a string on CellState -- the molecular
                    # module never hears about it, so no MUTATION_OCCURRED is
                    # emitted and the closed loop's first link never fires.
                    # MolecularModule.mutation_rate is read from config and
                    # then never used anywhere, so nothing introduces
                    # mutations spontaneously either.
                    #
                    # This introduces the mutation the cell already claims to
                    # carry. It invents nothing: the label, the gene and the
                    # substitution all come from the preset, and
                    # introduce_mutation validates the change against the
                    # reference protein and refuses anything it cannot place.
                    for label in (getattr(cell, 'mutations', None) or []):
                        gene, _, substitution = str(label).partition('_')
                        if gene and substitution:
                            try:
                                molecular.introduce_mutation(
                                    cell_id, gene, substitution)
                            except Exception as exc:
                                logger.debug(
                                    "could not realise seeded mutation %s on "
                                    "cell %s: %s", label, cell_id, exc)
                if epigenetic:
                    epigenetic.add_cell(cell_id, cell.cell_type)
                if circadian:
                    circadian.add_cell(cell_id)
                if morphogen:
                    morphogen.add_cell(cell_id, cell.position)
                if mechanics:
                    mechanics.add_cell(cell_id)
                if ar_signaling:
                    ar_signaling.add_cell(cell_id)

    def _subscribe_events(self):
        """Subscribe to key events for the dashboard event log."""
        bus = self.engine.event_bus

        # A type absent from this list is emitted into a void as far as a
        # run is concerned: the module fires it, nothing records it, and
        # the dashboard, the exporters and every test that reads
        # `runner.event_log` see a mechanism that never happened. Adding a
        # new EventType to the engine is therefore only half the wiring.
        important_types = [
            EventTypes.CELL_DIVIDED, EventTypes.CELL_DIED,
            EventTypes.CELL_TRANSFORMED, EventTypes.CANCER_KILLED,
            EventTypes.IMMUNE_ACTIVATED, EventTypes.IMMUNE_RECRUITED,
            EventTypes.METASTASIS_OCCURRED, EventTypes.HYPOXIA_DETECTED,
            EventTypes.EXOSOME_RELEASED, EventTypes.MUTATION_OCCURRED,
            EventTypes.TCELL_DIVIDED,
        ]

        def _make_handler(etype):
            def handler(data):
                self.event_log.append({
                    "time": self.engine.time,
                    "step": self.engine.step_count,
                    "event": etype,
                    "data": data,
                })
            return handler

        for etype in important_types:
            bus.subscribe(etype, _make_handler(etype))

    # ── Run ──────────────────────────────────────────────────────────

    def run(self, progress_callback=None):
        """Run the full simulation, collecting time-series data.

        Parameters
        ----------
        progress_callback : callable, optional
            Called with (current_step, total_steps) for Streamlit progress bars.
        """
        import io
        from contextlib import redirect_stdout

        if self.engine is None:
            self.build()

        total_steps = int(self.duration / self.dt)
        self.history.clear()
        self.cell_snapshots.clear()
        self.event_log.clear()
        if self.recorder is not None:
            self.recorder.events.clear()
            self.recorder.dropped = 0
        self._next_snapshot_time = None   # the frame clock restarts with the run

        # Record initial state
        self._record_snapshot()
        self.record_cell_snapshot()

        buf = io.StringIO()
        with redirect_stdout(buf), engine_blas_threads():
            for step_i in range(total_steps):
                self.engine.step()

                if step_i % self.record_interval == 0 or step_i == total_steps - 1:
                    self._record_snapshot()

                # Frames are on their own clock (see
                # snapshot_interval_hours), and the final state always
                # gets one even when it falls between frames.
                if (not self.record_cell_snapshot()
                        and step_i == total_steps - 1):
                    self._record_cell_snapshot()

                if progress_callback and step_i % 5 == 0:
                    progress_callback(step_i + 1, total_steps)

        if progress_callback:
            progress_callback(total_steps, total_steps)

    # ── Data capture ─────────────────────────────────────────────────

    def _record_snapshot(self):
        """Capture scalar time-series data."""
        state = self.engine.get_state()
        snap = SimulationSnapshot(
            time=state["time"],
            step=state["step_count"],
        )

        # Cellular
        cs = state.get("cellular", {})
        snap.n_cells = cs.get("n_cells", 0)
        snap.n_cancer = cs.get("n_cancer", 0)
        snap.n_normal = cs.get("n_normal", 0)
        snap.total_divisions = cs.get("total_divisions", 0)
        snap.total_deaths = cs.get("total_deaths", 0)
        snap.total_transformations = cs.get("total_transformations", 0)
        snap.avg_oxygen = cs.get("avg_oxygen", 0)
        snap.avg_dht_nM = cs.get("avg_dht_nM", 0.0)
        snap.avg_psa = state.get("ar_signaling", {}).get("psa_mean", 0.0)
        snap.psa_total = state.get("ar_signaling", {}).get("psa_total", 0.0)
        snap.psa_cancer_total = state.get("ar_signaling", {}).get("psa_cancer_total", 0.0)
        snap.serum_psa_relative = state.get("ar_signaling", {}).get(
            "serum_psa_relative_to_start", 0.0)
        snap.avg_glucose = cs.get("avg_glucose", 0)
        if self.clonal_fractions:
            cellular = self.engine.modules.get("cellular")
            counts = cellular.clone_counts() if cellular is not None else {}
            # One subclonal label is what a treatment can act on today;
            # with several, this reports the first and the full table is
            # cellular.clone_counts().
            first = next(iter(counts.values()), None)
            if first:
                snap.n_subclone_carriers = first["carriers"]
                snap.n_subclone_others = first["non_carriers"]
        esc = cs.get("escape", {})
        snap.n_escaped = esc.get("n_escaped", 0)
        snap.mean_mhc1 = esc.get("mean_mhc1", 0.0)
        snap.n_mhc1_lost = esc.get("n_below_recognition", 0)
        snap.n_escaped_without_display = esc.get(
            "n_escaped_without_display", 0)
        # The UNION, taken in escape_distribution rather than summed
        # here: the two counts overlap, because a total-loss cell is
        # both below the surface floor and displaying nothing, so
        # n_mhc1_lost + n_escaped_without_display would double-count it.
        snap.n_tcell_invisible = esc.get("n_tcell_invisible", 0)

        # Immune
        ims = state.get("immune", {})
        snap.n_immune = ims.get("n_immune_cells", 0)
        snap.n_activated = ims.get("n_activated", 0)
        snap.n_t_cells = ims.get("n_t_cells", 0)
        snap.n_nk_cells = ims.get("n_nk_cells", 0)
        snap.n_macrophages = ims.get("n_macrophages", 0)
        snap.total_kills = ims.get("total_kills", 0)

        # Vascular
        vs = state.get("vascular", {})
        snap.avg_cell_O2 = vs.get("avg_cell_O2", 0)
        snap.avg_cell_glucose = vs.get("avg_cell_glucose", 0)
        snap.hypoxic_regions = vs.get("hypoxic_regions", 0)

        # Lymphatic
        ls = state.get("lymphatic", {})
        snap.total_metastases = ls.get("total_metastases", 0)
        snap.immune_in_vessels = ls.get("immune_in_vessels", 0)
        snap.cancer_in_vessels = ls.get("cancer_in_vessels", 0)

        # Epigenetic
        es = state.get("epigenetic", {})
        snap.avg_methylation = es.get("avg_methylation", 0)
        snap.silenced_genes = es.get("silenced_genes", 0)

        # Circadian
        crs = state.get("circadian", {})
        snap.master_phase = crs.get("master_phase", 0)
        snap.synchrony = crs.get("synchrony", 0)

        # Morphogen
        ms = state.get("morphogen", {})
        snap.chemokine_max = float(ms.get("field_max", 0.0))
        snap.n_secreting = int(ms.get("n_secreting", 0))

        self.history.append(snap)

    def record_cell_snapshot(self, *_ignored) -> bool:
        """Record one animation frame if the frame interval has elapsed.

        Returns True if a snapshot was taken.

        This is public because nothing in the engine itself records
        anything. ``SimulationEngine.run()`` steps modules and returns;
        every caller that drives the engine that way -- the five files in
        ``cognisom/scenarios/``, the patent-pipeline page, the module
        demos -- finished with ``cell_snapshots`` empty, which is why a
        6 h run through them has no frames to render. Such a caller can
        now pass this method as that run()'s ``callback``, or call it from
        its own ``engine.step()`` loop, and get the same frames
        ``EngineRunner.run()`` records.

        ``*_ignored`` absorbs the argument ``SimulationEngine.run``
        passes its callback (the engine).
        """
        if self.engine is None:
            return False

        now = float(self.engine.time)
        interval = float(self.snapshot_interval_hours or 0.0)

        if self._next_snapshot_time is None:
            # First frame of this recording: anchor the clock here.
            self._snapshot_origin = now
            self._n_snapshots_taken = 0
        elif now < self._next_snapshot_time - 1e-9:
            return False

        self._record_cell_snapshot()
        self._n_snapshots_taken += 1
        if interval > 0.0:
            # Counted from the origin rather than from the last frame, so
            # dt's rounding cannot make the cadence drift over a long run.
            self._next_snapshot_time = (
                self._snapshot_origin + self._n_snapshots_taken * interval
            )
        else:
            self._next_snapshot_time = now
        return True

    def _record_cell_snapshot(self):
        """Capture cell and immune positions for 3D rendering."""
        snap = CellSnapshot(time=float(self.engine.time))
        mods = self.engine.modules

        # Cells
        cellular = mods.get("cellular")
        if cellular:
            alive = [c for c in cellular.cells.values() if c.alive]
            if alive:
                snap.cell_positions = np.array([c.position for c in alive])
                snap.cell_types = [c.cell_type for c in alive]
                snap.cell_phases = [c.phase for c in alive]
                snap.cell_oxygen = [float(c.oxygen) for c in alive]
                snap.cell_mhc1 = [float(c.mhc1_expression) for c in alive]
                snap.cell_ids = [c.cell_id for c in alive]
                if self.clonal_fractions:
                    label = next(iter(self.clonal_fractions))
                    snap.cell_subclone = [
                        label in (c.mutations or []) for c in alive]
                snap.cell_glucose = [float(c.glucose) for c in alive]
                snap.cell_atp = [float(c.atp) for c in alive]
                snap.cell_age = [float(c.age) for c in alive]
                # The hormonal axis, per cell. This engine's subject is a
                # drug acting on prostate tissue, and until now no
                # per-cell quantity from that axis was recorded at all --
                # so two runs under different treatment arms produced
                # stages that differed only in how many cells were left.
                #
                # dht_nM is the one worth drawing: it is set by the
                # testosterone field, which is one of the three signals
                # anything actually reads, so it varies cell to cell with
                # distance from a capillary and it is what castration and
                # enzalutamide move. ar_dependent is the per-cell gate
                # that decides whether moving it changes that cell's
                # fate, so the two are only informative together.
                # ONLY WHEN THE SIGNAL WAS ACTUALLY DRIVEN.
                #
                # `cell.dht_nM` defaults to TISSUE_DHT_REFERENCE_NM and
                # `_update_androgen` returns early when
                # `cell.testosterone_nM is None` (cellular_module.py), so
                # with ar_signaling or spatial off every cell keeps that
                # default. Recording it regardless put a FLAT CONSTANT on
                # the stage as a per-cell measurement, with nothing on
                # the prim to say so -- the same shape of defect as the
                # fabricated field surfaces this branch removed, one
                # layer down.
                #
                # A cell whose testosterone is None has no androgen
                # signal reaching it, which is a real state and not a
                # missing reading; the whole list is left EMPTY in that
                # case, which is what CellSnapshot.cell_dht_nM's own
                # docstring has always promised and what the writer's
                # `len(v) == len(ids)` guard then drops.
                if any(getattr(c, "testosterone_nM", None) is not None
                       for c in alive):
                    snap.cell_dht_nM = [float(c.dht_nM) for c in alive]
                    snap.cell_ar_dependent = [
                        bool(c.ar_dependent) for c in alive]

        # Immune
        immune = mods.get("immune")
        if immune:
            active = [ic for ic in immune.immune_cells.values() if not ic.in_blood]
            if active:
                snap.immune_positions = np.array([ic.position for ic in active])
                snap.immune_types = [ic.cell_type for ic in active]
                snap.immune_activated = [ic.activated for ic in active]
                snap.immune_ids = [ic.cell_id for ic in active]
                snap.immune_polarization = [
                    float(getattr(ic, 'polarization', 0.0))
                    if ic.cell_type == 'macrophage' else 0.0
                    for ic in active]

        # Capillaries
        vascular = mods.get("vascular")
        if vascular:
            for cap in vascular.capillaries.values():
                snap.capillary_starts.append(cap.start.tolist())
                snap.capillary_ends.append(cap.end.tolist())

        # Lymphatics
        lymphatic = mods.get("lymphatic")
        if lymphatic:
            for vessel in lymphatic.vessels.values():
                snap.lymph_starts.append(vessel.start.tolist())
                snap.lymph_ends.append(vessel.end.tolist())

        self.cell_snapshots.append(snap)

    # ── Convenience accessors ────────────────────────────────────────

    def get_inspection_history(self) -> List[Dict[str, Any]]:
        """Per-frame cell records for the frame-by-frame inspector.

        Reshapes the recorded snapshots into one dict per cell per
        frame, which is what a time scrubber needs to follow an
        individual cell across a run.

        Two fields a caller might expect are deliberately absent rather
        than filled in. There is no ``parent_id``, because the engine
        records no lineage: the division event names a parent and a
        daughter but nothing stores the edge. And there is no
        ``volume``, because CellState has no size at all. Inventing
        either would make the inspector display relationships and
        morphology the simulation never computed.
        """
        frames: List[Dict[str, Any]] = []
        for snap in self.cell_snapshots:
            if snap.cell_positions is None or len(snap.cell_ids) == 0:
                continue

            n = len(snap.cell_ids)

            def _at(seq, i, default=0.0):
                return seq[i] if i < len(seq) else default

            tissue = [
                {
                    "cell_id": snap.cell_ids[i],
                    "position": tuple(float(v) for v in snap.cell_positions[i]),
                    "cell_type": _at(snap.cell_types, i, "unknown"),
                    "phase": _at(snap.cell_phases, i, "?"),
                    # Snapshots record living cells only.
                    "alive": True,
                    "oxygen": float(_at(snap.cell_oxygen, i)),
                    "glucose": float(_at(snap.cell_glucose, i)),
                    "atp": float(_at(snap.cell_atp, i)),
                    "age": float(_at(snap.cell_age, i)),
                    "mhc1_expression": float(_at(snap.cell_mhc1, i)),
                    "compartment": "tissue",
                }
                for i in range(n)
            ]

            # The means and the counts are over TISSUE cells, computed
            # before the immune cells are added. "mean_oxygen" has always
            # meant the tissue's oxygen and still does; an immune cell has
            # no modelled oxygen, so including it would move the number
            # without changing what it is supposed to measure.
            def _mean(key):
                vals = [c[key] for c in tissue]
                return float(sum(vals) / len(vals)) if vals else 0.0

            n_alive = len(tissue)
            n_cancer = sum(1 for c in tissue if c["cell_type"] == "cancer")
            n_normal = sum(1 for c in tissue if c["cell_type"] == "normal")
            means = (_mean("oxygen"), _mean("glucose"), _mean("atp"))

            # ── the immune cells, which used to reach no 3D view ──────
            # Every snapshot records immune_positions/types/ids, and this
            # method read none of them: it built its list from snap.cell_*
            # alone and then reported n_immune from snap.immune_types
            # beside it. So on "From Simulation State" the metric said
            # there were immune cells and the picture contained none --
            # the T cells, NK cells and macrophages doing the killing
            # were the one population a viewer could not see.
            #
            # Quantities an immune cell does not have are NaN, not a
            # default. The convention is cell_renderer's own, set for
            # mhc1: "the old default was 1.0, which is the most
            # flattering reading available for a cell whose presentation
            # was never modelled". A zero here would be the opposite
            # error and just as false -- an immune cell is not a cell
            # with no oxygen, it is a cell whose oxygen this engine does
            # not track. NaN serialises to null and Plotly leaves the
            # marker off the colourscale instead of placing it at an end.
            immune: List[Dict[str, Any]] = []
            positions = snap.immune_positions
            if positions is not None and len(positions) > 0:
                unknown = float("nan")
                for j in range(len(positions)):
                    immune.append({
                        # NAMESPACED. CellularModule.next_cell_id and
                        # ImmuneModule.next_immune_id BOTH start at 0 and
                        # count independently, so a raw immune id
                        # collides with a tissue id -- measured on a 1 h
                        # Baseline run: 2118 rows, 2057 unique ids, 61
                        # duplicates, i.e. every immune cell. Merging the
                        # two populations into one list keyed by that id
                        # made the Scientific Inspector's picker
                        # (`next(c for c in frame_cells if c["cell_id"]
                        # == picked_id)`) return the TISSUE cell: filter
                        # to T_cell, pick id 3, and you read normal cell
                        # 3's phase, oxygen, ATP and history. The network
                        # tab's `{c["cell_id"]: c}` dropped 61 tissue
                        # cells the same way.
                        #
                        # The id is kept in `immune_id` so a consumer that
                        # needs to join back to the engine still can.
                        "cell_id": f"immune_{_at(snap.immune_ids, j, j)}",
                        "immune_id": _at(snap.immune_ids, j, j),
                        "position": tuple(float(v) for v in positions[j]),
                        # Lowercased. CELL_TYPE_COLORS (cell_renderer.py)
                        # and the PDB element/resname maps (exporters.py)
                        # key on 't_cell' / 'nk_cell', while the engine
                        # says 'T_cell' / 'NK_cell' -- so the immune cells
                        # this made visible rendered in the "unknown" grey
                        # and exported as UNK, indistinguishable from a
                        # normal cell. `cell_type_engine` keeps the
                        # engine's own spelling.
                        "cell_type": str(
                            _at(snap.immune_types, j, "immune")).lower(),
                        "cell_type_engine": _at(
                            snap.immune_types, j, "immune"),
                        "phase": "not modelled",
                        "alive": True,
                        "oxygen": unknown,
                        "glucose": unknown,
                        "atp": unknown,
                        "age": unknown,
                        "mhc1_expression": unknown,
                        "compartment": "immune",
                        # Recorded per immune cell and, before this, read
                        # by nothing outside the USD writer.
                        "activated": bool(_at(snap.immune_activated, j, False)),
                        "polarization": float(
                            _at(snap.immune_polarization, j, 0.0) or 0.0),
                    })

            frames.append({
                "time": float(snap.time),
                "cells": tissue + immune,
                "n_alive": n_alive,
                "n_cancer": n_cancer,
                "n_immune": len(snap.immune_types),
                "n_normal": n_normal,
                "mean_oxygen": means[0],
                "mean_glucose": means[1],
                "mean_atp": means[2],
            })
        return frames

    def get_lineage(self) -> Dict[str, Any]:
        """Reconstruct the division tree from the recorded event log.

        Ancestry is not stored on the cell -- CellState has no parent
        field -- but it is fully recoverable from the run, because every
        division emits an event naming both the parent and the daughter,
        and this runner records those events without a cap.

        Founders are the cells present in the first snapshot, plus any
        cell that appears as a parent without ever having been a
        daughter. Deaths and mutations are attached from their own
        events, so a node's mutation list is what that cell actually
        acquired rather than a sampled guess.

        Returns ``{"nodes": [...], "edges": [(parent_id, daughter_id)]}``,
        empty when nothing has been run.
        """
        nodes: Dict[int, Dict[str, Any]] = {}
        edges: List[tuple] = []

        def _founder(cell_id, cell_type, birth_time):
            return {
                "cell_id": cell_id,
                "parent_id": -1,
                "generation": 0,
                "birth_time": float(birth_time),
                "death_time": None,
                "death_cause": None,
                "cell_type": cell_type,
                "n_divisions": 0,
                "mutations": [],
            }

        # Seed generation zero from the initial population.
        if self.cell_snapshots:
            first = self.cell_snapshots[0]
            for i, cid in enumerate(first.cell_ids):
                ctype = (
                    first.cell_types[i] if i < len(first.cell_types) else "unknown"
                )
                nodes[cid] = _founder(cid, ctype, first.time)

        for entry in self.event_log:
            etype = entry.get("event")
            data = entry.get("data") or {}
            when = float(entry.get("time", 0.0))

            if etype == EventTypes.CELL_DIVIDED:
                parent_id = data.get("cell_id")
                daughter_id = data.get("daughter_id")
                if parent_id is None or daughter_id is None:
                    continue
                ctype = data.get("cell_type", "unknown")
                parent = nodes.get(parent_id)
                if parent is None:
                    # Divided without having been seen: treat as a founder
                    # rather than dropping the subtree it roots.
                    parent = nodes.setdefault(
                        parent_id, _founder(parent_id, ctype, when)
                    )
                parent["n_divisions"] += 1
                nodes[daughter_id] = {
                    "cell_id": daughter_id,
                    "parent_id": parent_id,
                    "generation": parent["generation"] + 1,
                    "birth_time": when,
                    "death_time": None,
                    "death_cause": None,
                    "cell_type": ctype,
                    "n_divisions": 0,
                    # A daughter inherits the parent's mutations, which is
                    # what the genome view does via fork().
                    "mutations": list(parent["mutations"]),
                }
                edges.append((parent_id, daughter_id))

            elif etype == EventTypes.CELL_DIED:
                node = nodes.get(data.get("cell_id"))
                if node is not None and node["death_time"] is None:
                    node["death_time"] = when
                    # What ended this cell, in the emitter's own word.
                    # A departure rides on CELL_DIED too, so this is the
                    # field that tells a leaf that left the tissue from
                    # one that was killed -- see deaths_by_cause.
                    node["death_cause"] = data.get("cause", "unknown")

            elif etype == EventTypes.CELL_TRANSFORMED:
                node = nodes.get(data.get("cell_id"))
                if node is not None:
                    node["cell_type"] = "cancer"

            elif etype == EventTypes.MUTATION_OCCURRED:
                node = nodes.get(data.get("cell_id"))
                if node is not None:
                    label = f"{data.get('gene', '?')}_{data.get('mutation', '?')}"
                    if label not in node["mutations"]:
                        node["mutations"].append(label)

        return {"nodes": list(nodes.values()), "edges": edges}

    def _drug_never_speeds_division(self, mod: str,
                                    params: Dict[str, Any]) -> Dict[str, Any]:
        """Keep a drug's scripted division time from SHORTENING the clock.

        The drug mappings in ``parameter_bridge`` carry a scripted
        cancer division time (18 h for an anti-androgen, 24 h for
        chemotherapy). Each was written as a SLOWDOWN against the
        compressed clock, whose untreated tumour divides every 8-12 h.
        On the measured clock the untreated tumour divides every 1,111
        h, and the same number applied verbatim made a treated tumour
        divide sixty times FASTER than an untreated one: a wild-type-AR
        patient on enzalutamide went from 1,499 to 15,693 cancer cells
        in four simulated days (found 2026-11-27 on the first run of
        that configuration longer than a week).

        A division time that is shorter than the one already in force
        is therefore dropped, and the run says so. This is the
        conservative half of a fix, not the whole of one: the mapping's
        intended slowdown is not re-applied as a ratio, because the
        baseline each number was written against is not recorded. With
        the AR module on, an anti-androgen's slowdown is computed from
        AR signalling anyway; for a drug class with no such mechanism
        in the engine, the measured clock now carries NO division
        effect from it, which is a stated gap rather than a wrong sign.
        """
        if mod != "cellular":
            return params
        kept = dict(params)
        for key in ("division_time_cancer", "division_time_normal"):
            if key not in kept:
                continue
            current = self.module_configs["cellular"].get(key)
            if current is not None and float(kept[key]) < float(current):
                self.treatment.notes.append(
                    f"the drug mapping's scripted {key} of {kept[key]} h "
                    f"was NOT applied: it is shorter than the {current} h "
                    f"already in force on the {self.clock} clock, and a "
                    f"number written as a slowdown must not speed "
                    f"division up")
                del kept[key]
        return kept

    def get_time_series(self) -> Dict[str, list]:
        """Return dict of lists suitable for Plotly / DataFrame."""
        keys = [
            "time", "step",
            "n_cells", "n_cancer", "n_normal",
            "total_divisions", "total_deaths", "total_transformations",
            "avg_oxygen", "avg_glucose", "avg_dht_nM", "avg_psa", "psa_total", "psa_cancer_total",
            "serum_psa_relative",
            "n_subclone_carriers", "n_subclone_others",
            "n_immune", "n_activated", "n_t_cells", "n_nk_cells", "n_macrophages",
            "total_kills",
            # Heritable immune escape. These were recorded on the
            # snapshot and left out of here, so no page could plot them
            # and the selection signal this item exists to show was
            # reachable only from a notebook.
            "n_escaped", "mean_mhc1", "n_mhc1_lost",
            "n_escaped_without_display", "n_tcell_invisible",
            "avg_cell_O2", "avg_cell_glucose", "hypoxic_regions",
            "total_metastases", "immune_in_vessels", "cancer_in_vessels",
            "avg_methylation", "silenced_genes",
            "master_phase", "synchrony",
            "chemokine_max", "n_secreting",
        ]
        result = {k: [] for k in keys}
        for snap in self.history:
            for k in keys:
                result[k].append(getattr(snap, k, 0))
        return result

    def get_final_state(self) -> Dict[str, Any]:
        """Return final engine state dict."""
        if self.engine:
            return self.engine.get_state()
        return {}

    def get_field_grids(self) -> Dict[str, Any]:
        """The spatial module's concentration grids, as they stand now.

        Returns ``{}`` when the spatial module did not run -- which is a
        real answer, not a failure, and the caller must say so rather
        than substituting a shape of the right size.

        WHY THIS EXISTS. ``SpatialModule`` has held a real 3D
        ``np.ndarray`` per field since it was written
        (``SpatialField.concentration``), and the dashboard's field
        viewer never asked for one: page 12's "3D Concentration Fields"
        tab called ``SpatialFieldRenderer.generate_demo_fields()``
        unconditionally -- a seeded RNG over an analytic radial formula
        -- and labelled the result nothing at all. It even offered a
        "VEGF" field, which is not one of the engine's signals. A viewer
        that cannot reach the data it depicts is the gap this closes.

        The grids are COPIES. The solver writes in place each step, and
        a view handed to Streamlit would change under a session that
        merely reran.

        ``units`` names what a number on each grid means, for the two
        fields this repo has committed to a scale for. A field whose
        units nothing in the repo states is reported as
        ``'not stated'`` rather than given a plausible one here.
        """
        if self.engine is None:
            return {}
        spatial = self.engine.modules.get("spatial")
        fields = getattr(spatial, "fields", None) or {}
        if not fields:
            return {}

        #: Only what the repo sources. oxygen is the dimensionless level
        #: cognisom/modules/oxygen_scale.py owns the anchor for;
        #: testosterone is nM, which is what ARSignalingModule reads and
        #: what the three verified anchors are quoted in. glucose,
        #: lactate, cytokine and ifn_gamma have no unit asserted anywhere
        #: in the modules engine, and inventing one here would be the
        #: same class of mistake as the fabricated fields.
        units = {
            "oxygen": "dimensionless level (x476.19 = mmHg)",
            "testosterone": "nM",
        }
        return {
            "grids": {
                name: np.array(f.concentration, dtype=float, copy=True)
                for name, f in fields.items()
            },
            "units": {name: units.get(name, "not stated") for name in fields},
            "resolution_um": float(getattr(spatial, "resolution", 0.0)),
            "time": float(self.engine.time),
        }

    def get_kill_interactions(self) -> List[Dict[str, Any]]:
        """Recorded immune kills as network edges: killer -> target.

        Killing is the ONLY cell-to-cell interaction this engine records
        with both ends identified, so it is the only edge type that can
        be drawn from a run. The network renderer's palette also names
        paracrine, juxtacrine, exosome, chemotaxis and inhibition; none
        of those is emitted by any module, and a viewer that mixes them
        in from a random number generator is showing five parts fiction
        to one part result.

        ``strength`` is deliberately absent. The recorder does not carry
        a magnitude for a kill, and the renderer's line width would
        happily render an invented one as a measurement.

        THE TWO ENDS ARE THE SAME POINT. ``chase_displacement`` caps a
        chase step at the remaining distance -- deliberately, so a cell
        closes on its target instead of oscillating across it -- so a
        killer that comes inside its 5 um kill radius in one step lands
        exactly on the target it then fires on. MEASURED 2026-12-15, 6 h
        Immunotherapy run: 7 kills, killer-target separation 0.000000 um
        for all 7, to machine precision. An edge drawn between these two
        ids therefore has zero length and renders as nothing. The caller
        wanting a picture should draw the POSITIONS as points: a kill is
        a point event in this engine, and the ids are what says who did
        it to whom, not where.

        Deduped: a T-cell kill emits both ``cancer_killed`` and
        ``cell_killed_by_tcell`` and the map sends both to the kill
        kind, so without this one kill becomes two identical edges and
        the edge count overstates the run.
        """
        from cognisom.visualization.interaction_recorder import (
            dedupe_kill_events,
        )
        rec = getattr(self, "recorder", None)
        events = dedupe_kill_events(list(getattr(rec, "events", None) or []))
        edges: List[Dict[str, Any]] = []
        for ev in events:
            if ev.kind != "kill":
                continue
            if ev.cell_id is None or ev.partner_id is None:
                continue
            edges.append({
                "source": int(ev.partner_id),   # the killer
                "target": int(ev.cell_id),      # the cell that died
                "type": "killing",
                "time": float(ev.time),
                "step": int(ev.step),
                "label": ev.label,
                # The coordinates the recorder holds, so an edge can be
                # drawn at all. A killed cell is gone from every later
                # frame and its killer has moved on, so a network that
                # could only look its endpoints up in the current cell
                # list would silently drop nearly every real kill while
                # reporting the full count. `position` is the TARGET's,
                # from the kill payload; `partner_position` is the
                # killer's, resolved inside the event callback in the
                # same step. Both are provenance-stamped on the event.
                "source_position": (
                    list(ev.partner_position) if ev.partner_position else None
                ),
                "target_position": (
                    list(ev.position) if ev.position else None
                ),
            })
        return edges

    def get_event_summary(self) -> Dict[str, int]:
        """Count events by type."""
        from collections import Counter
        counts = Counter(e["event"] for e in self.event_log)
        return dict(counts)

    def deaths_by_cause(self, cell_type: Optional[str] = None) -> Dict[str, int]:
        """How many cells died, split by what killed them.

        This is the engine's answer to "why", and it is the event log
        that answers it rather than a counter: ``_kill_cell`` names a
        cause at the moment of death ('hypoxia', 'androgen_withdrawal',
        'immune_killed') and that word rides on the CELL_DIED payload.

        DEPARTURES ARE NOT DEATHS AND ARE EXCLUDED HERE.
        ``CellularModule.depart_cell`` emits CELL_DIED for a cell that
        intravasated into a vessel or lymphatic, because every module
        tracking that cell has to drop it and CELL_DIED is the channel
        they all listen on. Its own docstring says so, and warns that a
        listener which starts filtering by cause must treat
        'intravasation' as a departure. This is that listener. Counting
        it would overstate the kill and break the reconciliation below.

        The result therefore SUMS TO ``total_deaths``, the engine's own
        count of deaths, which is what makes the breakdown safe to show
        beside the total: a cause that goes missing cannot hide inside
        a larger number, it makes the two disagree.
        ``test_a_death_says_what_killed_it.py`` asserts that equality.

        Parameters
        ----------
        cell_type : str, optional
            Count only deaths of this cell type ('cancer', 'normal').
            The reconciliation above holds only for the unfiltered call.

        Returns
        -------
        dict
            cause -> count, ordered most frequent first. Empty before a
            run, and empty for a run in which nothing died.
        """
        from collections import Counter

        counts: Counter = Counter()
        for entry in self.event_log:
            if entry.get("event") != EventTypes.CELL_DIED:
                continue
            data = entry.get("data") or {}
            cause = data.get("cause", "unknown")
            if cause in DEPARTURE_CAUSES:
                continue
            if cell_type is not None and data.get("cell_type") != cell_type:
                continue
            counts[cause] += 1
        return dict(counts.most_common())

    def departures_by_destination(self) -> Dict[str, int]:
        """Living cells that LEFT the tissue, by where they went.

        The other half of :meth:`deaths_by_cause`. Kept separate and
        named differently because a cell that intravasates is alive when
        it goes; folding it into a death toll would turn metastatic
        spread into apparent tumour control, which is the wrong sign.
        """
        from collections import Counter

        counts: Counter = Counter()
        for entry in self.event_log:
            if entry.get("event") != EventTypes.CELL_DIED:
                continue
            data = entry.get("data") or {}
            if data.get("cause", "unknown") not in DEPARTURE_CAUSES:
                continue
            counts[data.get("destination", "unknown")] += 1
        return dict(counts.most_common())

    def get_key_events(self) -> List[dict]:
        """Return high-importance events (kills, metastases, transformations)."""
        important = {
            EventTypes.CANCER_KILLED, EventTypes.METASTASIS_OCCURRED,
            EventTypes.CELL_TRANSFORMED, EventTypes.HYPOXIA_DETECTED,
            EventTypes.IMMUNE_ACTIVATED,
        }
        return [e for e in self.event_log if e["event"] in important]

    def get_cell_snapshot_at(self, index: int = -1) -> Optional[CellSnapshot]:
        """Get cell positions snapshot at given recording index."""
        if self.cell_snapshots:
            return self.cell_snapshots[index]
        return None

    # ── Serialization helpers (for RunManager persistence) ──────────

    def serialize_cell_snapshots(self) -> List[Dict[str, Any]]:
        """Convert cell snapshots to a list of dicts with numpy arrays.

        Used by RunManager to persist snapshots via ArtifactStore.
        """
        serialized = []
        for i, snap in enumerate(self.cell_snapshots):
            entry: Dict[str, Any] = {"index": i}
            if snap.cell_positions is not None:
                entry["cell_positions"] = snap.cell_positions
                entry["cell_types"] = snap.cell_types
                entry["cell_phases"] = snap.cell_phases
                entry["cell_oxygen"] = np.array(snap.cell_oxygen, dtype=np.float32)
            if snap.immune_positions is not None:
                entry["immune_positions"] = snap.immune_positions
                entry["immune_types"] = snap.immune_types
                entry["immune_activated"] = snap.immune_activated
            serialized.append(entry)
        return serialized

    def get_final_metrics(self) -> Dict[str, Any]:
        """Extract final snapshot metrics for storage in SimulationRun entity."""
        if not self.history:
            return {}
        final = self.history[-1]
        return {
            "final_cancer": final.n_cancer,
            "final_normal": final.n_normal,
            "final_immune": final.n_immune,
            "total_kills": final.total_kills,
            "total_divisions": final.total_divisions,
            "total_deaths": final.total_deaths,
            "total_transformations": final.total_transformations,
            "total_metastases": final.total_metastases,
            "avg_oxygen": final.avg_oxygen,
            "avg_glucose": final.avg_glucose,
            "total_steps": final.step,
            "final_time": final.time,
        }
