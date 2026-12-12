"""Per-cell androgen receptor signalling, driven by each cell's tissue DHT.

This is the consumer of the testosterone signal. The field puts free
testosterone at every cell; CellularModule turns that into a tissue DHT
level per cell (``cell.dht_nM``, Titus 2005 at eugonadal supply, with
the intracrine share castration does not touch); and this module runs
the library-sourced AR pathway -- AR transcription, translation, DHT
binding, PSA induction -- in every live cell with that DHT as its
androgen supply. PSA is the readout.

The coupling
------------
The pathway (``ReactionNetworkBuilder.build_ar_signaling``) feeds its
DHT species at a constant rate ``DHT_input`` and degrades the AR-DHT
complex at ``k_complex_deg``; nothing else removes DHT once bound, so
the complex can never exceed ``DHT_input / k_complex_deg`` (the supply
bound the AR tests pin). This module sets, for each cell,

    DHT_input = k_complex_deg * dht_nM

so that bound is the cell's tissue DHT: at steady state the complex IS
the tissue DHT the measurements report (13.7 nM eugonadal, Titus 2005),
and a castrate tissue at 25% carries a complex at 25%.

What it predicts, and what it does not
--------------------------------------
With the library's ``K_psa`` of 0.5 nM the PSA induction term is 96%
saturated at 13.7 nM and 87% at 3.4 nM, so castration lowers steady
PSA by about 10%. The clinic sees serum PSA fall by well over 90% under
androgen deprivation. The gap is the K_psa category error recorded on
2026-10-17 (an AR-DNA affinity used as a transcriptional Km), already
marked xfail in the AR tests, and now a number the engine shows rather
than a note.

Cost: one batched BDF solve per engine step over all live cells, with
the block-diagonal Jacobian sparsity declared -- about 2 ms for 100
cells, so it is on by default. The system is stiff (DHT turns over in
seconds against AR protein in days) and an explicit solver silently
fabricates mass; see the 10-17 note before changing the method.
"""

from __future__ import annotations

import contextlib
import io
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from cognisom.core.event_bus import EventTypes
from cognisom.core.module_base import SimulationModule
from cognisom.engine.py.pharmacology.exposure import (
    accumulation_fraction,
    exposure_fraction,
    penetration_report,
    scale_activity,
)
from cognisom.engine.py.pharmacology.serum_marker import (
    SERUM_PSA_HALF_LIFE_DAYS,
    advance_serum,
    serum_report,
)
from cognisom.modules.cellular_module import TISSUE_DHT_REFERENCE_NM

log = logging.getLogger(__name__)

#: Hours of integration used to find a steady state. The slowest species,
#: AR protein at k_deg 0.1 /h, is settled to 1e-8 well before this.
STEADY_STATE_HOURS = 4000.0


class ARSignalingModule(SimulationModule):
    """The AR/PSA pathway in every live cell, at that cell's tissue DHT."""

    def __init__(self, config: Dict = None):
        super().__init__(config)
        self.name = "ARSignalingModule"
        self.rtol = float(self.config.get('rtol', 1e-6))
        self.atol = float(self.config.get('atol', 1e-9))

        # Fraction of the AR-DHT complex's TRANSCRIPTIONAL activity an
        # anti-androgen blocks, in [0, 1]. 0 = untreated.
        #
        # This exists because the obvious lever does not work. The drug
        # class used to be mapped to a tenfold cut in k_bind, the AR-DHT
        # association rate, and that is INERT: measured on this very
        # system, cutting k_bind by 100x moves the steady-state complex
        # from 19.9998 to 19.9790 nM and PSA not at all. The complex is
        # SUPPLY-bound, not affinity-bound -- AR sits at ~4.3e4 nM, so
        # every DHT molecule that arrives is captured whatever the
        # affinity, and the complex settles at DHT_input/k_complex_deg.
        # Lowering affinity only raises free DHT.
        #
        # The real mechanism is downstream and the library's own AR entry
        # states it: enzalutamide "inhibits AR signaling at three levels
        # -- competitively blocks androgen binding..., inhibits AR
        # nuclear translocation..., and prevents AR binding to DNA",
        # which is also what Tran et al. 2009 (Science 324:787, PMID
        # 19359544) characterise for MDV3100: reduced nuclear
        # translocation, impaired DNA binding at androgen response
        # elements, and impaired coactivator recruitment. Two of those
        # three are after the complex has formed, so the complex is the
        # wrong place to intervene and its OUTPUT is the right one.
        self.transcriptional_block = float(
            self.config.get('ar_transcriptional_block', 0.0))

        # ── when the drug is an AGONIST on this patient's receptor ──
        #
        # A blockade is one case of a general quantity: what the drug does
        # to the transcription the AR-DHT complex drives. For most
        # patients that is suppression, and `ar_transcriptional_block`
        # expresses it as 1 - activity. But an AR variant can instead
        # make the same drug an ACTIVATOR, and then the factor is above 1
        # and no amount of "block" can express it.
        #
        # MEASURED, Balbas et al., eLife 2013;2:e00499, PMID 23580326
        # (open access, read in full). One AR-dependent EGFP reporter in
        # LNCaP-Pb.PSE.EGFP, geometric-mean fluorescence, with vehicle
        # baselines that match each other to within 1% so the two rows
        # are directly comparable:
        #
        #     AR          vehicle   enzalutamide   DHT
        #     wild type     348         66.4       1554
        #     F876L         345       1,051        1699
        #
        # So on wild-type AR enzalutamide suppresses to 66.4/348 = 0.191
        # of baseline, and on F876L it ACTIVATES to 1051/345 = 3.05 of
        # baseline -- which is 1051/1699 = 62% of what DHT itself
        # achieves, so it is a PARTIAL agonist and not a full one. A
        # separate CV1 luciferase assay in the same paper gives ~50-fold
        # induction; the reporter figures are used here because they
        # carry a matched untreated baseline, which is what this ratio
        # has to be measured against.
        #
        # The factor is set directly rather than derived from the block,
        # and defaults to exactly 1 - block so every existing run is
        # bit-identical.
        activity = self.config.get('ar_transcriptional_activity', None)
        self.transcriptional_activity = (
            (1.0 - self.transcriptional_block) if activity is None
            else float(activity))

        # ── when only SOME cells carry the receptor variant ─────────
        #
        # `transcriptional_activity` is one number for the whole tumour,
        # which is right when every cell has the same receptor. When a
        # resistance variant is subclonal the same drug does two opposite
        # things in one tissue: it blocks the wild-type cells and drives
        # the carriers. {'label': 'AR_F877L', 'activity': 3.05} says
        # which cells are carriers (by the mutation label the cellular
        # module put on them, inherited at division) and what the drug
        # does to them; every other cell keeps `transcriptional_activity`.
        # Absent, nothing below is consulted and every run is unchanged.
        variant = self.config.get('ar_variant_activity') or None
        self.variant_label: Optional[str] = None
        self.variant_activity: Optional[float] = None
        if variant:
            self.variant_label = str(variant['label'])
            self.variant_activity = float(variant['activity'])

        # ── how much of the drug this cell actually sees ─────────────
        #
        # One number for the whole tumour says every cancer cell sees
        # the same drug, whether it is against a capillary or 200 um
        # into a nodule. That was not a modelling choice, it was the
        # absence of one. `drug_half_distance_um` is the distance over
        # which the drug halves, measured from the nearest capillary by
        # the same geometry the oxygen path uses; None keeps the uniform
        # behaviour exactly, to the bit, and is the default because
        # enzalutamide's own PK supports it (see
        # engine/py/pharmacology/exposure.py for both halves of that
        # argument and what is NOT known).
        half = self.config.get('drug_half_distance_um', None)
        self.drug_half_distance_um = None if half is None else float(half)
        # How long the drug takes to reach steady state, in days. None
        # means "already at steady state at hour 0", which is what every
        # run did before this existed and is still the default -- the
        # same convention drug_half_distance_um uses for uniform
        # penetration. ENZALUTAMIDE_PK['half_life_days'] (5.8, Gibbons
        # 2015) is the value to pass for a run long enough to care; see
        # accumulation_fraction for why a week-long run at full effect
        # overstates the drug.
        accum = self.config.get('drug_accumulation_half_life_days', None)
        self.drug_accumulation_half_life_days = (
            None if accum is None else float(accum))
        # The module's own clock. Modules are not given one, so the
        # elapsed hours are accumulated in update().
        self._elapsed_hours = 0.0
        # Serum PSA: what a blood test reads, as against what the cells
        # hold. See pharmacology.serum_marker. It is an OUTPUT only --
        # nothing in the engine reads it back, so it cannot move a run.
        # None means no clearance lag (serum tracks the tumour pool).
        self.serum_psa_half_life_days = self.config.get(
            'serum_psa_half_life_days', SERUM_PSA_HALF_LIFE_DAYS)
        if (self.serum_psa_half_life_days is not None
                and float(self.serum_psa_half_life_days) <= 0.0):
            raise ValueError(
                "serum_psa_half_life_days must be positive; None means "
                "serum PSA tracks the tumour pool with no lag")
        self.serum_psa: Optional[float] = None
        self.serum_psa_start: Optional[float] = None
        if (self.drug_half_distance_um is not None
                and self.drug_half_distance_um <= 0.0):
            raise ValueError(
                "drug_half_distance_um must be positive; None means the "
                "drug reaches every cell equally")
        self.vascular_module = None

        self.system = None
        self.rhs = None
        self.params: Dict[str, float] = {}
        self.species: List[str] = []
        self._i: Dict[str, int] = {}

        # One row per mapped cell, in `ids` order.
        self.ids: List[int] = []
        self.index: Dict[int, int] = {}
        self.Y = np.zeros((0, 0), dtype=float)
        self.eugonadal_state: Optional[np.ndarray] = None

        self.cellular_module = None
        self._sparsity_n = -1
        self._sparsity = None
        self.total_steps = 0
        self.total_rhs_evals = 0
        self.failed_solves = 0

    # ── setup ─────────────────────────────────────────────────────

    def initialize(self):
        from cognisom.genomics.reaction_builder import library_ar_system

        self.system = library_ar_system()
        self.rhs = self.system.get_rhs_func()
        self.params = dict(self.system.parameters)
        self.species = list(self.system.species_names)
        self._i = {name: i for i, name in enumerate(self.species)}
        self.Y = np.zeros((0, len(self.species)), dtype=float)

        # Every cell starts in equilibrium with the eugonadal supply. AR
        # protein settles over days; a run that started from zeros would
        # show PSA rising for its whole length and call it biology.
        self.eugonadal_state = self.steady_state(TISSUE_DHT_REFERENCE_NM)

        self.subscribe(EventTypes.CELL_DIVIDED, self._on_cell_divided)
        self.subscribe(EventTypes.CELL_DIED, self._on_cell_died)
        log.info("ARSignalingModule: %d species, eugonadal PSA %.1f",
                 len(self.species), self.eugonadal_state[self._i["PSA"]])

    def set_cellular_module(self, cellular_module):
        self.cellular_module = cellular_module

    def set_vascular_module(self, vascular_module):
        """Needed only to limit drug penetration; absent, exposure is
        uniform and this module behaves exactly as it did."""
        self.vascular_module = vascular_module

    def accumulated_fraction(self) -> float:
        """Fraction of steady-state plasma level reached by now.

        1.0 unless the run asked for pharmacokinetics, so this is
        identity by default. Separate from drug_exposure_of because the
        two are different quantities -- one is WHEN, the other is
        WHERE -- and a single number could not report both.
        """
        return accumulation_fraction(
            self._elapsed_hours, self.drug_accumulation_half_life_days)

    def drug_exposure_of(self, cell_id: int) -> float:
        """Fraction of the plasma drug level this cell sees, in [0, 1].

        WHERE times WHEN. The spatial term is the fraction of the
        perivascular level at this cell's distance from a capillary; the
        temporal term is the fraction of steady state the plasma level
        has itself reached. They are independent and multiply: a cell
        far from a vessel on day 1 sees little of a little.

        Exactly 1.0 when neither is configured, so every run that asks
        for neither penetration limits nor pharmacokinetics is
        unchanged. The spatial term alone is 1.0 when no half-distance
        is given, and also when no vascular module is linked: a run with
        no vessels has no geometry to answer with, and inventing a
        gradient from nothing would be worse than the uniform
        assumption it replaces.
        """
        in_time = self.accumulated_fraction()
        if self.drug_half_distance_um is None:
            return in_time
        if self.vascular_module is None:
            return in_time
        cells = getattr(self.cellular_module, 'cells', None) or {}
        cell = cells.get(cell_id)
        if cell is None:
            return in_time
        # _serving_capillary, NOT _nearest_capillary: the cached one.
        # The assignment is a fact about geometry and the vascular
        # module already solves it once per cell per position -- its own
        # docstring measures the uncached path at 17.9 s of that
        # module's 18.8 s on a 6,120-cell slab. This is called per cell
        # per step, so taking the raw loop here would have put that cost
        # back, twice over.
        _cap, distance = self.vascular_module._serving_capillary(cell)
        return exposure_fraction(
            distance, self.drug_half_distance_um) * in_time

    def dht_input_for(self, dht_nM: float) -> float:
        """The supply rate whose complex bound is this tissue DHT."""
        return float(self.params['k_complex_deg']) * max(0.0, float(dht_nM))

    def steady_state(self, dht_nM: float) -> np.ndarray:
        """The pathway's equilibrium at a tissue DHT, by stiff integration."""
        from scipy.integrate import solve_ivp
        params = dict(self.params)
        params['DHT_input'] = self.dht_input_for(dht_nM)
        y0 = np.array(self.system.species_initial, dtype=float)
        sol = solve_ivp(lambda t, y: self.rhs(t, y, params), (0.0, STEADY_STATE_HOURS),
                        y0, method="LSODA", rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"AR steady state failed: {sol.message}")
        return sol.y[:, -1]

    # ── population ────────────────────────────────────────────────

    def add_cell(self, cell_id: int, state: Optional[np.ndarray] = None) -> None:
        if cell_id in self.index or self.eugonadal_state is None:
            return
        row = np.array(self.eugonadal_state if state is None else state, dtype=float)
        self.index[cell_id] = len(self.ids)
        self.ids.append(int(cell_id))
        self.Y = np.vstack([self.Y, row[None, :]]) if len(self.Y) else row[None, :].copy()

    def remove_cell(self, cell_id: int) -> None:
        i = self.index.pop(cell_id, None)
        if i is None:
            return
        last = len(self.ids) - 1
        if i != last:
            self.ids[i] = self.ids[last]
            self.index[self.ids[i]] = i
            self.Y[i] = self.Y[last]
        self.ids.pop()
        self.Y = self.Y[:last]

    def state_of(self, cell_id: int) -> Optional[np.ndarray]:
        i = self.index.get(cell_id)
        return None if i is None else self.Y[i].copy()

    def species_of(self, cell_id: int, name: str) -> Optional[float]:
        i = self.index.get(cell_id)
        return None if i is None else float(self.Y[i, self._i[name]])

    def psa_of(self, cell_id: int) -> Optional[float]:
        return self.species_of(cell_id, "PSA")

    def signalling_fraction(self, cell_id: int) -> Optional[float]:
        """The cell's ACTIVE AR signalling as a fraction of the untreated
        eugonadal steady state; None if the cell is not mapped. This is
        the one number the cellular module reads.

        Clamped to [0, activity], which is [0, 1] for every untreated or
        suppressed cell and the whole point for an agonist-driven one.
        The docstring used to say [0, 1] unconditionally, which was true
        only while suppression was the only thing a drug could do.

        Two things reduce it, and they are different: less androgen
        reaching the receptor (castration, which lowers the complex) and
        an anti-androgen blocking what the complex does (which does not
        lower the complex at all). A tumour under both is suppressed by
        the product. And one thing RAISES it above 1: a drug that is an
        agonist on this patient's receptor variant.
        """
        value = self.species_of(cell_id, "AR_DHT")
        if value is None or self.eugonadal_state is None:
            return None
        ref = float(self.eugonadal_state[self._i["AR_DHT"]])
        if ref <= 0:
            return None
        activity = self.activity_of(cell_id)
        active = (value / ref) * activity
        # The ceiling is the activity factor, not 1.0. It was 1.0 because
        # only suppression could happen, and a hard 1.0 would silently
        # discard the entire agonist effect: an F876L cell under
        # enzalutamide is MORE AR-driven than an untreated patient, which
        # is the whole point, and clamping it to "normal" would report a
        # treated patient as untreated. Downstream this is handled
        # correctly, but NOT the way this comment used to say: it claimed
        # 3.05 "makes the cancer cycle about three times faster". It does
        # not. cellular_module's gate divides the interval only while
        # signalling is BELOW AR_INTACT_ABOVE, so 3.05 leaves it exactly
        # where 1.00 does -- MEASURED 2026-12-02, 1111.0 h at both. The
        # gate is one-sided deliberately (Balbas 2013), so the code was
        # right and the comment was wrong; do not "fix" the gate to match
        # the old sentence. The rest of it does hold: the
        # androgen-withdrawal hazard only fires below a threshold, so an
        # agonist-driven cell correctly does not die of deprivation.
        #
        # Worth knowing before spreading drive: 3.05 times any plausible
        # drive multiplier is still above the band, so ar_drive_sigma
        # grades 19,997 of 20,000 F877L carriers not at all. The spread
        # can only grade cells already at or below the band.
        ceiling = max(1.0, activity)
        suppressed = float(min(ceiling, max(0.0, active)))
        # Intrinsic per-cell drive, applied LAST so the clamp above
        # keeps meaning what it meant: the ceiling is about what the
        # DRUG can do to this receptor, and a cell's own drive is a
        # separate multiplier on top.
        #
        # NOT identity by default. This comment used to say it was, and
        # that stopped being true when cellular_module's default moved
        # to AR_DRIVE_SIGMA_SOURCED = 0.34; the sentence was simply
        # never updated. MEASURED 2026-12-12 on a default-config
        # CellularModule: 400 cancer cells drew 400 DISTINCT drives
        # spanning 0.409-3.046, mean 1.075. Identity holds in exactly
        # two cases, both decided in cellular_module.add_cell: a run
        # that sets ar_drive_sigma to 0, and any NON-cancer cell at any
        # sigma, because cell.ar_drive is only ever written for
        # cell_type == 'cancer' and _drive_of falls through to its 1.0.
        # Pinned counts do not move despite this -- see
        # test_the_spread_is_on_by_default_and_still_changes_no_count
        # -- because both AR couplings read suppression_fraction, which
        # divides drive out, and NOT absolute signalling.
        return suppressed * self._drive_of(cell_id)

    def _drive_of(self, cell_id: int) -> float:
        """This cell's intrinsic AR drive multiplier, or 1.0."""
        cells = getattr(self.cellular_module, 'cells', None) or {}
        cell = cells.get(cell_id)
        return float(getattr(cell, 'ar_drive', 1.0) or 1.0) if cell else 1.0

    def suppression_fraction(self, cell_id: int) -> Optional[float]:
        """How far TREATMENT has pushed this cell below its own
        baseline, with intrinsic drive divided out.

        ``signalling_fraction`` answers "how AR-driven is this cell",
        which is what proliferation should follow. This answers "how
        much has this cell been deprived", which is what an
        androgen-withdrawal death hazard should follow. They are the
        same number until a run gives cells different drives, and then
        they must not be confused: a cell with intrinsically low drive
        is not a cell in withdrawal, and keying the hazard on the
        former would kill cells of deprivation in an untreated tumour.
        """
        value = self.signalling_fraction(cell_id)
        if value is None:
            return None
        drive = self._drive_of(cell_id)
        return value / drive if drive > 0 else value

    def activity_of(self, cell_id: int) -> float:
        """What the drug does to THIS cell's AR-driven transcription.

        Two things decide it: which receptor this cell carries, and how
        much of the drug reaches where it sits. The receptor part is the
        variant lookup below. The exposure part scales the DEPARTURE
        from untreated, so it works the same way on a blockade and on
        the agonist a receptor variant can turn one into -- a carrier
        far from a vessel gets less agonist drive, exactly as a
        wild-type cell there gets less blockade.
        """
        activity = self.transcriptional_activity
        if self.variant_label is not None:
            cells = getattr(self.cellular_module, 'cells', None) or {}
            cell = cells.get(cell_id)
            if cell is not None and self.variant_label in (
                    getattr(cell, 'mutations', None) or []):
                activity = float(self.variant_activity)
        # Either term alone is enough to scale the drug's effect. The
        # gate used to test the half-distance only, so a run that asked
        # for pharmacokinetics but not penetration limits would have
        # computed the accumulation and then never applied it -- the
        # exact shape of defect this project calls "built but never
        # connected".
        if (self.drug_half_distance_um is None
                and self.drug_accumulation_half_life_days is None):
            return activity
        return scale_activity(activity, self.drug_exposure_of(cell_id))

    # ── stepping ──────────────────────────────────────────────────

    def _dht_of_live_cells(self) -> np.ndarray:
        """Tissue DHT per mapped row; drops rows whose cell is gone."""
        cells = getattr(self.cellular_module, 'cells', None) or {}
        for cell_id in list(self.ids):
            cell = cells.get(cell_id)
            if cell is None or not getattr(cell, 'alive', False):
                self.remove_cell(cell_id)
        return np.array([float(getattr(cells[c], 'dht_nM', TISSUE_DHT_REFERENCE_NM))
                         for c in self.ids], dtype=float)

    def _sparsity_for(self, n: int):
        """Jacobian sparsity for ``n`` cells: n diagonal blocks of ones(k, k).

        The cells are independent -- cell i's species never appear in
        cell j's equations -- so the Jacobian of the stacked (n x k)
        system is exactly block diagonal, and telling BDF so is what
        keeps its finite-difference Jacobian to k column groups instead
        of n*k.

        The pattern is pure arithmetic, so it is built directly rather
        than by handing ``scipy.sparse.block_diag`` a Python list of n
        small matrices. That list was 1.65 s of the module's 3.75 s at
        6,120 cells -- 44%, and the single largest cost in the module,
        larger than the rhs (2.4%) and the sparse LU put together. It
        was also paid about every other step, because the row count
        changes whenever a cell divides or dies and that misses the
        cache below. Direct construction of the same matrix is 219x
        faster (51.5 ms -> 0.24 ms at n = 6,120, k = 6).

        Every row of a block-diagonal matrix with dense k x k blocks has
        exactly k entries, so ``indptr`` is a uniform stride and the
        column indices of row i are the k columns of its own block. The
        result is asserted identical to the block_diag form -- shape,
        indptr, indices, data and dtypes -- in
        tests/test_ar_signaling.py, because this matrix decides the
        column grouping, which decides the finite-difference Jacobian,
        which decides every number downstream.
        """
        if n != self._sparsity_n:
            from scipy.sparse import csr_matrix
            k = len(self.species)
            rows = n * k
            indptr = np.arange(rows + 1, dtype=np.int32) * k
            block_start = (np.arange(rows, dtype=np.int32) // k) * k
            indices = (np.repeat(block_start, k)
                       + np.tile(np.arange(k, dtype=np.int32), rows))
            data = np.ones(rows * k, dtype=float)
            self._sparsity = csr_matrix((data, indices, indptr),
                                        shape=(rows, rows))
            self._sparsity_n = n
        return self._sparsity

    def update(self, dt: float):
        # Advanced before the early returns: the drug keeps
        # accumulating in a step where this module has nothing to
        # solve, and a clock that stalled would make the ramp depend on
        # how many cells happened to be mapped.
        self._elapsed_hours += float(dt)
        if self.rhs is None or self.cellular_module is None:
            return
        try:
            self._solve_cells(dt)
        finally:
            # After the cells, on every path out of the solve: a step
            # with no cells left still clears serum PSA, and that decay
            # after the last cell dies is the half-life a clinic
            # measures after surgery.
            self._advance_serum(dt)

    def _cancer_psa_total(self) -> float:
        """PSA summed over live cancer cells: the serum pool's source."""
        if not self.ids:
            return 0.0
        cells = getattr(self.cellular_module, 'cells', None) or {}
        cancer = np.array([getattr(cells.get(c), 'cell_type', '') == 'cancer'
                           for c in self.ids])
        if not cancer.any():
            return 0.0
        return float(self.Y[:, self._i["PSA"]][cancer].sum())

    def _advance_serum(self, dt: float) -> None:
        source = self._cancer_psa_total()
        if self.serum_psa is None:
            # In balance with the tumour that existed before the run.
            self.serum_psa = source
            self.serum_psa_start = source
            return
        self.serum_psa = advance_serum(
            self.serum_psa, source, dt, self.serum_psa_half_life_days)

    def _solve_cells(self, dt: float) -> None:
        dht = self._dht_of_live_cells()
        n = len(self.ids)
        if n == 0:
            return
        from scipy.integrate import solve_ivp
        k = len(self.species)
        params = dict(self.params)
        params['DHT_input'] = np.array([self.dht_input_for(v) for v in dht])
        if self.variant_label is not None:
            # One factor per cell, in `ids` order: the carriers are
            # driven and the rest are blocked, in the same solve.
            params['k_psa_tx'] = self.params['k_psa_tx'] * np.array(
                [self.activity_of(c) for c in self.ids], dtype=float)
        elif self.transcriptional_activity != 1.0:
            # The drug acts on what the complex DOES, so it scales the
            # transcription the complex drives, not the complex itself.
            # self.params stays the pristine library system, and
            # eugonadal_state stays the UNTREATED reference, so a treated
            # cell reads below 1.0 against an untreated patient -- or
            # ABOVE 1.0 when the drug is an agonist on this receptor.
            # Keyed on the activity, not on the block, so an agonist
            # (activity > 1) is applied and not skipped.
            params['k_psa_tx'] = (self.params['k_psa_tx']
                                  * self.transcriptional_activity)

        def f(t, yf):
            return self.rhs(t, yf.reshape(n, k), params).ravel()

        sol = solve_ivp(f, (0.0, float(dt)), self.Y.ravel(), method="BDF",
                        rtol=self.rtol, atol=self.atol,
                        jac_sparsity=self._sparsity_for(n))
        self.total_steps += 1
        self.total_rhs_evals += int(sol.nfev)
        if not sol.success:
            self.failed_solves += 1
            if self.failed_solves == 1:
                log.warning("ARSignalingModule: BDF step failed (%s); state held.", sol.message)
            return
        self.Y = sol.y[:, -1].reshape(n, k)

    # ── events ────────────────────────────────────────────────────

    def _on_cell_divided(self, data):
        parent = data.get('cell_id') if isinstance(data, dict) else None
        daughter = data.get('daughter_id') if isinstance(data, dict) else None
        if daughter is None:
            return
        # The daughter shares the parent's cytoplasm: same receptor, same
        # complex, same PSA transcript -- not a fresh eugonadal cell.
        self.add_cell(int(daughter), state=self.state_of(parent) if parent is not None else None)

    def _on_cell_died(self, data):
        cell_id = data.get('cell_id') if isinstance(data, dict) else None
        if cell_id is not None:
            self.remove_cell(int(cell_id))

    # ── state ─────────────────────────────────────────────────────

    def get_state(self) -> Dict[str, Any]:
        n = len(self.ids)
        state: Dict[str, Any] = {
            'n_cells': n,
            'total_steps': self.total_steps,
            'rhs_evals_per_step': (self.total_rhs_evals / self.total_steps
                                   if self.total_steps else 0.0),
            'failed_solves': self.failed_solves,
            'eugonadal_psa': (float(self.eugonadal_state[self._i["PSA"]])
                              if self.eugonadal_state is not None else 0.0),
            'K_psa_nM': float(self.params.get('K_psa', 0.0)),
            # Whether the drug reached every cell equally, and what
            # that rested on. Uniform is a CLAIM here, not a silence.
            'drug_half_distance_um': self.drug_half_distance_um,
            'drug_exposure_uniform': self.drug_half_distance_um is None,
            'drug_penetration_sources': penetration_report(),
        }
        if self.drug_half_distance_um is not None and self.ids:
            seen = [self.drug_exposure_of(cid) for cid in self.ids]
            state['drug_exposure_mean'] = float(sum(seen) / len(seen))
            state['drug_exposure_min'] = float(min(seen))
            state['drug_exposure_max'] = float(max(seen))
            # The cells the drug effectively missed, at Primeau's own
            # "not exposed to detectable concentrations" reading of it.
            state['n_cells_below_10pct_exposure'] = int(
                sum(1 for e in seen if e < 0.1))
        if n:
            for name in ("AR", "AR_DHT", "PSA"):
                col = self.Y[:, self._i[name]]
                state[f'{name.lower()}_mean'] = float(col.mean())
            state['psa_min'] = float(self.Y[:, self._i["PSA"]].min())
            # Totals, not means: serum PSA is what the whole gland secretes,
            # so the clinical fall under castration shows up here as fewer
            # cells as much as less PSA per cell. Split by the cell type the
            # cellular module holds, because benign luminal cells make PSA
            # too and a tumour's share is the number a clinic follows.
            psa = self.Y[:, self._i["PSA"]]
            state['psa_total'] = float(psa.sum())
            state['psa_cancer_total'] = self._cancer_psa_total()
            state['psa_max'] = float(self.Y[:, self._i["PSA"]].max())
            state['psa_relative_to_eugonadal'] = (
                state['psa_mean'] / state['eugonadal_psa'] if state['eugonadal_psa'] else 0.0)
        else:
            state.update(psa_mean=0.0, ar_dht_mean=0.0, ar_mean=0.0, psa_total=0.0, psa_cancer_total=0.0)
        # Serum PSA: the quantity a clinic follows. Before the first
        # step the pool is in balance with the tumour, so it reads as
        # the tumour total and the ratio as 1.
        serum = (self.serum_psa if self.serum_psa is not None
                 else state['psa_cancer_total'])
        start = (self.serum_psa_start if self.serum_psa_start is not None
                 else state['psa_cancer_total'])
        state['serum_psa'] = float(serum)
        state['serum_psa_relative_to_start'] = (
            float(serum / start) if start else 0.0)
        state['serum_psa_half_life_days'] = self.serum_psa_half_life_days
        state['serum_psa_source'] = serum_report()
        return state
