"""Tissue diffusion has to actually do something, and in the right time unit.

Before this, the tissue engine's diffusion stage was a no-op that still cost
~0.4-1.5 h of wall clock per run. Two independent reasons, both measured here:

  * **No sources or sinks.** ``MultiGPUDiffusionSolver.step`` documents that
    sources and sinks "are **not implemented**, and never were", so the fields
    stayed at their uniform initial values and the Laplacian was identically
    zero at every step. Measured directly: 20 substeps left the field
    bit-identical to its initial state.

  * **Hours passed as seconds.** ``cfg.dt`` is in hours and the field
    coefficients are in um^2/s, so each step advanced 0.01 s of diffusion
    instead of 0.01 h -- 3600x too slow, which for oxygen is a diffusion
    length sqrt(3600) = 60x shorter than intended.

The second cannot be fixed inside the explicit scheme: with the conversion
right, oxygen gives D*dt/dx^2 = 720 against an explicit 3-D limit of 1/6, so
stability would need 4320 substeps per step instead of 5. Hence the implicit
solver, and hence ``TissueScaleConfig.implicit_diffusion``.

``test_the_explicit_scheme_is_still_a_no_op`` pins the old behaviour on
purpose. It is not an endorsement -- it is there so that the explicit path
cannot be quietly "fixed" by converting the units, which would make it
unstable rather than correct.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from cognisom.core.tissue_config import CAPILLARY_PO2, TissueScaleConfig
from cognisom.core.tissue_engine import TissueSimulationEngine


@pytest.fixture(autouse=True)
def _quiet(caplog):
    caplog.set_level(logging.ERROR)


def _run(implicit: bool, steps: int = 20, uptake_multiplier: float = 1.0):
    cfg = TissueScaleConfig.small_test()
    cfg.implicit_diffusion = implicit
    cfg.duration = cfg.dt * steps
    if uptake_multiplier != 1.0:
        ox = cfg.fields["oxygen"]
        ox.uptake_per_cell_per_hour *= uptake_multiplier
    engine = TissueSimulationEngine(cfg)
    engine.initialize()
    before = [f.copy() for f in engine._diffusion._fields["oxygen"]]
    for _ in range(steps):
        engine.step()
    after = engine._diffusion._fields["oxygen"]
    return before, after


def _max_change(before, after) -> float:
    return max(float(np.abs(a - b).max()) for a, b in zip(before, after))


def test_the_explicit_scheme_is_still_a_no_op():
    """Pinned deliberately: the explicit path consumes nothing and moves nothing.

    Kept so the unit bug cannot be "fixed" here by multiplying dt by 3600 --
    that would make this path unstable, not correct. The fix is the implicit
    scheme.
    """
    before, after = _run(implicit=False)

    assert _max_change(before, after) == 0.0, (
        "the explicit path has no sources or sinks, so a uniform field must "
        "stay exactly uniform; if this moved, something now injects mass"
    )


def test_the_implicit_scheme_actually_consumes_oxygen():
    """The whole point: cells take up oxygen, so the field must move."""
    before, after = _run(implicit=True)

    change = _max_change(before, after)
    assert change > 0.0, "oxygen did not move; uptake is not reaching the solver"

    lo = min(float(f.min()) for f in after)
    hi = max(float(f.max()) for f in after)
    assert lo < hi, "no gradient formed, so nothing is consuming locally"
    # Backward Euler is monotone -- (I - rL)^-1 has non-negative entries -- so
    # the field cannot genuinely exceed its boundary value. That boundary is
    # the field's OWN initial_value, which _place_vessels pins the vessel
    # voxels at; for oxygen it is CAPILLARY_PO2 = 40/760 = 0.0526.
    #
    # It is NOT 0.21. This compared against 0.21 until 2026-12-13 -- a ceiling
    # 3.99x above the thing it guards -- so the field could have risen almost
    # fourfold past its boundary and this still passed. MEASURED headroom at
    # the time: hi = 0.0526316 against a ceiling of 0.210001, i.e. 0.157
    # absolute of slack in a guard whose stated purpose is that there is none.
    # The 0.21 came from the modules engine, where 0.21 IS arterial; this
    # engine is in fractions of an atmosphere and 0.21 would be 159.6 mmHg.
    #
    # What is left is float32 rounding, a few ULP that does NOT grow with step
    # count. The tolerance is sized for that, not for drift.
    ceiling = TissueScaleConfig.small_test().fields["oxygen"].initial_value
    assert ceiling == CAPILLARY_PO2, (
        "the oxygen field's boundary is no longer CAPILLARY_PO2, so this "
        "guard is measuring against the wrong number again")
    assert hi <= ceiling + 1e-6, (
        f"oxygen exceeded its {ceiling:.7f} boundary "
        f"({ceiling * 760:.1f} mmHg) by {hi - ceiling:.3e}")
    assert lo >= 0.0, "oxygen went negative"


@pytest.mark.timeout(400)   # four converged solves; ~63 s here, slower on CI
def test_depletion_tracks_the_diffusion_length():
    """Raising uptake must deepen the gradient, the way sqrt(D/k) says.

    This is the check that the coupling is physical rather than merely
    non-zero. lambda = sqrt(D/k) falls as k rises, so more of the domain sits
    beyond supply range and the minimum drops monotonically.

    CORRECTION, measured 2026-10-14. An earlier version of this note claimed
    that k = 714/h (~1000x the configured rate) reaches physiological 100-200 um
    penetration, citing ~81% depletion. That figure was an artefact of the
    DEFAULT 5 substeps, where k*dt = 1.43 and the operator split grossly
    over-consumes. Converged, the same k gives 9.9%, not 81%:

        substeps   k*dt     O2 min    depleted
               5   1.4286   0.05306      74.7%
              20   0.3571   0.11722      44.2%
             150   0.0476   0.18139      13.6%

    Raising k alone then SATURATES near 10%, because the sinks are too sparse
    to drain a slab: 10,000 cells in a 100^3 grid is 1% voxel occupancy, and
    oxygen refills each isolated sink from its neighbours faster than one cell
    can empty it. Density is the dominant lever. Holding k at 71.4/h and
    varying only cell count:

        cells      occupancy   O2 min    depleted
         10,000         1.0%   0.19072       9.2%
         50,000         5.0%   0.17849      15.0%
        200,000        20.0%   0.15994      23.8%
        600,000        60.0%   0.12500      40.5%

    Real tissue at a 10 um voxel is about one cell per voxel -- 100% occupancy
    -- so the preset is ~100x too sparse. Also note sqrt(D/k) is the uniform-
    consumption diffusion length and overstates depletion here by ~1/sqrt(occupancy).
    Calibrating density and rate is a biology decision, not a solver one, so
    this test asserts the ordering rather than any particular depth.
    """
    depths = []
    for mult in (1.0, 10.0, 100.0):
        _, after = _run(implicit=True, steps=30, uptake_multiplier=mult)
        depths.append(min(float(f.min()) for f in after))

    assert depths[0] > depths[1] > depths[2], (
        f"oxygen minimum should fall as uptake rises; got {depths}"
    )


def test_the_implicit_scheme_advances_real_time_not_seconds_as_hours():
    """dt is hours; the solver is handed seconds.

    With uptake switched off, the only difference between the two paths is the
    time unit, and the implicit path must spread a perturbation markedly
    further for the same cfg.dt because it advances 3600x more diffusion.
    """
    cfg = TissueScaleConfig.small_test()
    cfg.implicit_diffusion = True
    for fc in cfg.fields.values():
        fc.uptake_per_cell_per_hour = 0.0
    cfg.duration = cfg.dt * 3

    engine = TissueSimulationEngine(cfg)
    engine.initialize()
    # Dent one interior voxel so there is a gradient for either path to move.
    field = engine._diffusion._fields["oxygen"][0]
    centre = tuple(s // 2 for s in field.shape)
    field[centre] = 0.0
    start = float(field[centre])

    engine.step()
    recovered_implicit = float(engine._diffusion._fields["oxygen"][0][centre])

    cfg2 = TissueScaleConfig.small_test()
    cfg2.implicit_diffusion = False
    for fc in cfg2.fields.values():
        fc.uptake_per_cell_per_hour = 0.0
    cfg2.duration = cfg2.dt * 3
    engine2 = TissueSimulationEngine(cfg2)
    engine2.initialize()
    field2 = engine2._diffusion._fields["oxygen"][0]
    field2[centre] = 0.0
    engine2.step()
    recovered_explicit = float(engine2._diffusion._fields["oxygen"][0][centre])

    assert recovered_implicit > recovered_explicit, (
        f"the implicit path advances dt in seconds (3600x more diffusion) so "
        f"the dent should refill much further: implicit {recovered_implicit:.6f} "
        f"vs explicit {recovered_explicit:.6f} from {start:.6f}"
    )


def test_a_chemokine_carries_no_uptake():
    """CXCL12 is secreted, not consumed, so it must not be given a sink.

    Secretion is still not modelled, so this field stays uniform -- which is
    worth pinning, because giving it an uptake would make it decay toward zero
    and look like a working gradient.
    """
    cfg = TissueScaleConfig()
    assert cfg.fields["cxcl12"].uptake_per_cell_per_hour == 0.0


def test_oxygen_and_glucose_uptake_follow_the_q_over_arterial_convention():
    """k = q_volumetric / C_arterial, as spatial_module argues it must be.

    Checked against the named constants rather than against literals. The
    literals were 0.15/0.21 and 0.2/5.0, and both numerators have since been
    replaced by sourced values (76x and 24x up) while the supply moved from
    inspired air to the top of physioxia. What this test is for is the
    CONVENTION -- that the stored rate is a volumetric demand divided by the
    supply it was measured against -- and that survives recalibration, which
    a literal does not.
    """
    from cognisom.core.tissue_config import (
        GLUCOSE_Q_MM_PER_HOUR, OXYGEN_Q_PER_HOUR)

    cfg = TissueScaleConfig()
    oxygen = cfg.fields["oxygen"]
    glucose = cfg.fields["glucose"]

    assert oxygen.uptake_per_cell_per_hour == pytest.approx(
        OXYGEN_Q_PER_HOUR / oxygen.initial_value)
    assert glucose.uptake_per_cell_per_hour == pytest.approx(
        GLUCOSE_Q_MM_PER_HOUR / glucose.initial_value)

    # The convention has a consequence worth pinning: the zeroth-order demand
    # recovered at the supply level is the sourced q, whatever the supply is
    # called.
    assert oxygen.uptake_per_cell_per_hour * oxygen.initial_value == \
        pytest.approx(OXYGEN_Q_PER_HOUR)
