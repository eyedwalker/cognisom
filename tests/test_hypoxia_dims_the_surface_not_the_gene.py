"""Hypoxia reaches MHC-I, in the right units, on the right path.

The measured curve (Estephan et al., EMBO J 2025;44:903-922, Fig 2C --
HT29 at 21/2/1/0.5/<0.1% O2, Hill n = 2.56, half-point 6.2 mmHg, floor
0.373) has been in ``core/antigen_presentation.py`` since 2026-10-22
with exactly one caller, ``core/tissue_engine.py``, which is a DIFFERENT
engine from the one ``EngineRunner`` drives. In the module path
``cell.oxygen`` reached one decision only -- death below the anoxic
level -- so a cell at 5 mmHg presented antigen identically to one at
90 mmHg.

This file pins the wiring, and it exists because of two defects that
tests already in the suite could not see:

**The units were wrong at the one caller there was.** The curve is in
FRACTIONS OF AN ATMOSPHERE; the oxygen field is in its own normalised
units where 0.21 means an arterial 100 mmHg. One field unit is
476.19 mmHg where one atmosphere-fraction is 760. ``tissue_engine``
passed the field value straight in, which put the measured 6.2 mmHg
half-point at 3.9 mmHg and understated the loss -- worst in the
1-10 mmHg band, the only band the half-point is near and the one a
viable hypoxic compartment lives in. The existing tests missed it
because they assert the column is bounded in [0, 1] and rises with
oxygen, and a scale error preserves both. So the tests here assert
WHERE the curve sits, not that it is a curve.

**The floor means hypoxia dims a cell, it cannot hide one.** 0.373 is
a measured floor, so at zero oxygen a cancer cell at the 0.3 clonal
baseline still presents 0.112 -- above the T-cell display gate's 0.05.
The effect therefore acts through the GRADED ``mhc_level`` term in the
kill rule and through NK missing-self, not by silencing recognition.
Two tests below pin that, because the tempting claim ("hypoxia hides
the tumour from T cells") is the one this implementation does not
support.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cognisom.core import antigen_presentation as ap
from cognisom.modules import cellular_module as cm
from cognisom.modules.cellular_module import CellularModule
from cognisom.modules.immune_module import ImmuneModule, _mhc1_surface_of

#: The field's own scale, from vascular_module: 0.21 -> 100 mmHg.
MMHG_PER_FIELD_UNIT = 100.0 / 0.21


# ---------------------------------------------------------------------------
# The units
# ---------------------------------------------------------------------------

def test_the_conversion_is_the_ratio_of_the_two_published_anchors():
    """Not a fitted constant: two stated anchors divided."""
    assert ap.ATM_PER_FIELD_UNIT == pytest.approx(
        (100.0 / 0.21) / 760.0, rel=1e-12)
    assert ap.ATM_PER_FIELD_UNIT == pytest.approx(0.626566, abs=1e-6)
    # The arterial field value must come out as the arterial pressure
    # the field's own docstring claims for it.
    arterial_mmhg = ap.FIELD_ARTERIAL * ap.ATM_PER_FIELD_UNIT * ap.MMHG_PER_ATM
    assert arterial_mmhg == pytest.approx(100.0, abs=1e-9)


def test_the_half_point_lands_where_estephan_measured_it():
    """6.2 mmHg, in FIELD units, must give the half-maximal factor.

    This is the assertion the scale error could not survive, and the
    reason it is written in mmHg rather than in either internal unit:
    mmHg is what the measurement is quoted in.
    """
    half_mmhg = ap.HYPOXIC_HALF_O2 * ap.MMHG_PER_ATM
    assert half_mmhg == pytest.approx(6.25, abs=0.1), (
        "precondition: the curve's half-point should be ~6.2 mmHg")

    expected = ap.HYPOXIC_FLOOR + (1.0 - ap.HYPOXIC_FLOOR) / 2.0
    got = float(ap.hypoxic_factor_from_field(half_mmhg / MMHG_PER_FIELD_UNIT))
    assert got == pytest.approx(expected, abs=0.005), (
        f"at the measured half-point the factor should be {expected:.3f}, "
        f"got {got:.3f}")


def test_a_field_value_passed_straight_in_understates_the_loss():
    """The mutation guard: the conversion must be load-bearing.

    Delete the ``* ATM_PER_FIELD_UNIT`` and this fails. It pins the
    DIRECTION too, because a scale error that happened to exaggerate
    hypoxia would be a different bug with a different consequence.
    """
    half_field = ap.HYPOXIC_HALF_O2 * ap.MMHG_PER_ATM / MMHG_PER_FIELD_UNIT
    converted = float(ap.hypoxic_factor_from_field(half_field))
    raw = float(ap.hypoxic_factor(half_field))
    assert raw > converted + 0.05, (
        "passing a field value to hypoxic_factor must give a measurably "
        f"MORE presenting cell (raw {raw:.3f} vs converted {converted:.3f})"
    )
    # And the error is worst in the band that matters. 1-10 mmHg is
    # where a viable hypoxic compartment lives.
    band = np.array([1.0, 3.0, 6.0, 10.0]) / MMHG_PER_FIELD_UNIT
    gap = np.abs(np.asarray(ap.hypoxic_factor(band))
                 - np.asarray(ap.hypoxic_factor_from_field(band)))
    far = np.array([60.0, 100.0]) / MMHG_PER_FIELD_UNIT
    gap_far = np.abs(np.asarray(ap.hypoxic_factor(far))
                     - np.asarray(ap.hypoxic_factor_from_field(far)))
    assert gap.max() > 10.0 * gap_far.max()


def test_the_curve_is_a_floor_not_a_silencing():
    """Zero oxygen leaves 0.373 of the normoxic level, by measurement."""
    assert float(ap.hypoxic_factor_from_field(0.0)) == pytest.approx(
        ap.HYPOXIC_FLOOR, abs=1e-12)
    assert float(ap.hypoxic_factor_from_field(ap.FIELD_ARTERIAL)) > 0.99
    # Monotone, and the floor is a hard lower bound at every oxygen.
    o2 = np.linspace(0.0, ap.FIELD_ARTERIAL, 50)
    f = np.asarray(ap.hypoxic_factor_from_field(o2), dtype=float)
    assert np.all(np.diff(f) >= -1e-12)
    assert f.min() >= ap.HYPOXIC_FLOOR - 1e-12 and f.max() <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# The engine-side switch
# ---------------------------------------------------------------------------

def _cellular(**cfg):
    base = {"n_normal_cells": 0, "n_cancer_cells": 0}
    base.update(cfg)
    return CellularModule(base)


def _one_cancer_cell(module, oxygen):
    cid = module.add_cell(position=np.array([10.0, 10.0, 10.0]),
                          cell_type="cancer")
    cell = module.cells[cid]
    cell.oxygen = float(oxygen)
    return cell


def test_it_is_off_by_default_and_that_leaves_the_surface_equal_to_the_gene():
    """The default engine is unchanged -- every kill count in the suite
    depends on this."""
    module = _cellular()
    assert module.mhc1_hypoxia == cm.MHC1_HYPOXIA_OFF
    cell = _one_cancer_cell(module, oxygen=0.0)      # as hypoxic as it gets
    clonal = cell.mhc1_expression
    module._update_mhc1_hypoxia(cell)
    assert cell.mhc1_hypoxic_factor == 1.0
    assert cell.mhc1_surface == pytest.approx(clonal)


def test_an_unknown_mode_is_refused_at_construction():
    with pytest.raises(ValueError, match="mhc1_hypoxia"):
        _cellular(mhc1_hypoxia="measured_ish")
    # And the typo is named, so the message is actionable.
    with pytest.raises(ValueError, match="measured_ish"):
        _cellular(mhc1_hypoxia="measured_ish")


def test_a_hypoxic_cell_loses_surface_mhc1_without_losing_the_gene():
    """The loss is post-transcriptional, which is what the paper found:
    MHC-I mRNA goes UP under hypoxia while the protein falls. So the
    clonal level must be untouched and only the surface move."""
    module = _cellular(mhc1_hypoxia=cm.MHC1_HYPOXIA_MEASURED)
    cell = _one_cancer_cell(module, oxygen=2.0 / MMHG_PER_FIELD_UNIT)
    clonal = cell.mhc1_expression
    assert clonal > 0.0, "precondition: the cell must present something"

    module._update_mhc1_hypoxia(cell)
    assert cell.mhc1_expression == pytest.approx(clonal), (
        "the clonal level is the gene, and hypoxia does not touch it")
    assert ap.HYPOXIC_FLOOR <= cell.mhc1_hypoxic_factor < 0.6
    assert cell.mhc1_surface == pytest.approx(
        clonal * cell.mhc1_hypoxic_factor)

    # A comfortable cell in the same engine is left alone, so the effect
    # is the oxygen's and not the mode's.
    easy = _one_cancer_cell(module, oxygen=ap.FIELD_ARTERIAL)
    module._update_mhc1_hypoxia(easy)
    assert easy.mhc1_hypoxic_factor > 0.99


def test_the_factor_is_set_during_an_ordinary_step_not_only_when_called():
    """The hook has to be ON the per-cell path, or none of this runs."""
    module = _cellular(mhc1_hypoxia=cm.MHC1_HYPOXIA_MEASURED)
    cell = _one_cancer_cell(module, oxygen=1.0 / MMHG_PER_FIELD_UNIT)
    assert cell.mhc1_hypoxic_factor == 1.0, "precondition: starts unsuppressed"
    module.update(0.05)
    assert cell.mhc1_hypoxic_factor < 0.5


def test_a_daughter_is_not_briefly_fully_visible():
    """A new CellState defaults to factor 1.0. If division does not
    carry the parent's factor over, every mitosis in a hypoxic region
    emits a cell that presents at its full normoxic level until the next
    step -- a flicker of visibility that nothing measured supports."""
    module = _cellular(mhc1_hypoxia=cm.MHC1_HYPOXIA_MEASURED)
    parent = _one_cancer_cell(module, oxygen=0.5 / MMHG_PER_FIELD_UNIT)
    module._update_mhc1_hypoxia(parent)
    assert parent.mhc1_hypoxic_factor < 0.5, "precondition: parent suppressed"

    before = set(module.cells)
    module._divide_cell(parent.cell_id)
    new = [module.cells[i] for i in set(module.cells) - before]
    assert len(new) == 1, "precondition: division produced one daughter"
    assert new[0].mhc1_hypoxic_factor == pytest.approx(
        parent.mhc1_hypoxic_factor)


def test_the_report_keeps_the_two_causes_of_a_dark_tumour_separable():
    """B2M loss and hypoxia both lower the surface level and need
    different interventions, so the report must not collapse them."""
    module = _cellular(mhc1_hypoxia=cm.MHC1_HYPOXIA_MEASURED)
    cell = _one_cancer_cell(module, oxygen=1.0 / MMHG_PER_FIELD_UNIT)
    module._update_mhc1_hypoxia(cell)
    rep = module.escape_distribution()
    assert rep["mean_mhc1_hypoxic_factor"] < 0.5
    assert rep["mean_mhc1_clonal"] == pytest.approx(cell.mhc1_expression)
    assert rep["mean_mhc1"] == pytest.approx(
        rep["mean_mhc1_clonal"] * rep["mean_mhc1_hypoxic_factor"])
    # mean_mhc1 is now the SURFACE level; it used to be the clonal one.
    assert rep["mean_mhc1"] < rep["mean_mhc1_clonal"]


# ---------------------------------------------------------------------------
# What reads it
# ---------------------------------------------------------------------------

class _Stub:
    """A target carrying only the fields the recognition paths read."""

    def __init__(self, mhc1=0.9, factor=None):
        self.mhc1_expression = mhc1
        self.pdl1_expression = 0.0
        self.mutations = []
        if factor is not None:
            self.mhc1_hypoxic_factor = factor
            self.mhc1_surface = mhc1 * factor


class _TStub:
    def __init__(self, match):
        self.cell_type = "T_cell"
        self.active_tcr_match = match
        self.polarization = 0.0
        self.cell_id = -1
        self.in_blood = False
        self.position = np.zeros(3, dtype=np.float32)


class _Match:
    affinity = 0.9
    presentation = None
    is_exhausted = False
    tcr = None


def test_a_fixture_without_the_new_field_still_reads_as_fully_visible():
    """`_mhc1_surface_of` has a fallback, and that fallback is what keeps
    every pre-existing test fixture meaning what it meant. This pins it
    so the fallback is not quietly removed."""
    assert _mhc1_surface_of(_Stub(mhc1=0.7)) == pytest.approx(0.7)
    assert _mhc1_surface_of(_Stub(mhc1=0.7, factor=0.5)) == pytest.approx(0.35)
    assert _mhc1_surface_of(object()) == pytest.approx(1.0)


def test_the_t_cell_kill_signal_is_scaled_by_the_hypoxic_factor():
    """The graded path. mhc_level enters the kill rule multiplicatively,
    so this is where Estephan's effect on CD8 recognition lives."""
    m = ImmuneModule({"n_t_cells": 0, "n_nk_cells": 0, "n_macrophages": 0})
    tcell = _TStub(_Match())
    bright = m._target_kill_probability(tcell, _Stub(mhc1=0.9, factor=1.0))
    dim = m._target_kill_probability(
        tcell, _Stub(mhc1=0.9, factor=ap.HYPOXIC_FLOOR))
    assert bright > 0.0, "precondition: a cognate pair must kill at all"
    assert dim < bright, (
        "a hypoxic target must be harder to kill than a normoxic one with "
        f"the same clonal level (bright {bright:.4f}, dim {dim:.4f})")
    # And the clonal level alone must not explain it: the two stubs
    # differ ONLY in the factor.
    assert _Stub(mhc1=0.9, factor=1.0).mhc1_expression == pytest.approx(
        _Stub(mhc1=0.9, factor=ap.HYPOXIC_FLOOR).mhc1_expression)


def test_hypoxia_alone_cannot_push_a_cell_under_the_t_cell_display_gate():
    """The honest limitation, asserted rather than described.

    The gate is 0.05 and lenient by design; the measured floor is 0.373.
    A cancer cell at the 0.3 archetype baseline bottoms out at 0.112. If
    this test ever fails, either the gate moved or the floor did, and the
    claim "hypoxia does not silence T-cell recognition through this path"
    has to be rewritten rather than repeated.
    """
    # 0.3 is the lowest clonal level anywhere in the repo: it is the
    # cancer_epithelial archetype in antigen_presentation.BASELINE and,
    # independently, the value _seed_cancer stamps on a founder in the
    # module path. Both are checked so the claim covers both engines and
    # fails loudly if either moves.
    assert ap.BASELINE[5] == pytest.approx(0.3)
    module = _cellular(n_cancer_cells=3, mhc1_hypoxia=cm.MHC1_HYPOXIA_MEASURED)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        module.initialize()
    seeded = [c for c in module.cells.values() if c.cell_type == "cancer"]
    assert seeded, "precondition: the engine seeded cancer cells"
    lowest_clonal = min(c.mhc1_expression for c in seeded)
    assert lowest_clonal == pytest.approx(0.3)

    worst = lowest_clonal * ap.HYPOXIC_FLOOR
    assert worst == pytest.approx(0.1119, abs=1e-3)
    assert worst > 0.05, (
        "hypoxia alone still cannot make a cell dark to the display gate")
    # Driving those founders fully anoxic must leave every one of them
    # visible to the gate -- the claim, measured rather than argued.
    for cell in seeded:
        cell.oxygen = 0.0
        module._update_mhc1_hypoxia(cell)
    assert all(c.mhc1_surface > 0.05 for c in seeded)


def test_nk_missing_self_reads_the_surface_so_hypoxia_raises_nk_killing():
    """The direction is opposite to the T-cell path, and that is the
    biology: less class I is less inhibition of an NK cell."""
    m = ImmuneModule({"n_t_cells": 0, "n_nk_cells": 0, "n_macrophages": 0,
                      "nk_graded_missing_self": True})
    bright = m._nk_untyped_decision(_Stub(mhc1=0.9, factor=1.0))
    dim = m._nk_untyped_decision(_Stub(mhc1=0.9, factor=ap.HYPOXIC_FLOOR))
    assert dim.firing_fraction > bright.firing_fraction, (
        "a hypoxic target shows less self, so the NK compartment should "
        "integrate MORE activating signal "
        f"(bright {bright.firing_fraction:.4f}, "
        f"dim {dim.firing_fraction:.4f})")
