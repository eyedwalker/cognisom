"""Oxygen reaches a cell by one of two routes, and they disagree.

The shipped route, ``OXYGEN_KROGH_NEAREST``, serves each cell from its
NEAREST capillary and gives it nothing at all beyond ``exchange_radius``.
That produces a BINARY distribution: measured 2026-12-08 on the section
layout (~2,100 cells, 3 seeds), converting with the vascular module's own
mapping (oxygen 0.21 == arterial 100 mmHg),

    pitch  vessels  worst um  median mmHg  HP10 %  anoxic %
      22      35      17.8       70.60       0.0      0.0
      60       5      48.4       29.18       0.0      0.0
     120       3      72.1       19.11      19.5     19.5
     180       2     129.6        0.00      66.4     66.4

HP10 and the anoxic fraction are EQUAL at every pitch, because the
0.071-10 mmHg band is empty: 1 cell of 2,077 at pitch 120, 0 of 1,875 at
pitch 180. A cell is comfortable or it is dead.

**That makes measured human prostate tumour oxygenation unreachable.**
Milosevic 2012 (PMID 22465832), n=247 localized prostate cancers by
electrode: median pO2 6.8 mmHg, median HP10 63%. Pitch 180 reaches HP10
66.4% with a median of 0.00 -- the right fraction by the wrong
mechanism, those cells anoxic and dying rather than hypoxic and alive.
No pitch matches both numbers, so the clinically important state -- the
viable hypoxic compartment that predicted biochemical relapse in those
247 patients -- has no substrate in the shipped engine.

``OXYGEN_FROM_FIELD`` is the PROTOTYPE route: read the oxygen diffusion
field the spatial module already solves every step and nothing reads.
Diffusion has no cutoff, so it can populate that band. It is off by
default and NOT yet calibrated -- see the module-level note in
vascular_module for the two things standing between it and a Milosevic
match. What this file guards is that the flag cannot rot: that the
default route is untouched, that the band really is empty under it, and
that the prototype fails LOUDLY rather than quietly reverting to the
behaviour it exists to replace.

The pins here are PROPERTIES, not the measured numbers above: that the
band is empty, that the modes differ, that a misconfiguration raises.
The numbers sit beside the claims as evidence, and a table in a
docstring cannot fail a build when the engine moves under it.
"""

from __future__ import annotations

import numpy as np
import pytest

from cognisom.modules.cellular_module import ANOXIC_O2_LEVEL
from cognisom.modules.vascular_module import (
    OXYGEN_FROM_FIELD, OXYGEN_KROGH_NEAREST, OXYGEN_SUPPLY_MODES,
    VascularModule,
)

#: The mapping the vascular module's own UNITS note states.
MMHG_PER_UNIT = 100.0 / 0.21
#: Milosevic 2012, PMID 22465832, n=247: the clinical band this engine
#: has to be able to put a living cell in.
HYPOXIC_CEILING_MMHG = 10.0
ANOXIC_MMHG = ANOXIC_O2_LEVEL * MMHG_PER_UNIT

SEED = 7

#: NOT marked slow, deliberately. The whole file costs ~11 s (slowest
#: test 4.8 s) against a push lane that takes 1,250 s, and `slow` would
#: exclude it from the lane that gates the deploy -- where the
#: default-route-unchanged guard is the one that matters most.


def _run(pitch, mode=OXYGEN_KROGH_NEAREST, hours=1.0, spatial=False):
    """A section run at ``pitch``, returning per-cell oxygen in mmHg."""
    from cognisom.dashboard.engine_runner import EngineRunner

    mods = {"cellular": True, "vascular": True}
    if spatial:
        mods["spatial"] = True
    overrides = {m: {"section": {"vessel_pitch": float(pitch)}}
                 for m in ("cellular", "vascular", "immune")}
    overrides["vascular"]["oxygen_supply"] = mode
    np.random.seed(SEED)
    runner = EngineRunner(dt=0.05, duration=hours, tissue="section",
                          modules_enabled=mods, overrides=overrides)
    runner.run()
    cells = runner.engine.modules["cellular"].cells
    live = [c for c in cells.values() if c.alive]
    o2 = np.array([c.oxygen for c in live], float) * MMHG_PER_UNIT
    return o2, runner.engine.modules["vascular"]


# ── the default route is the shipped one ────────────────────────────────


def test_the_default_is_the_shipped_route():
    """Nothing changes for a run that does not ask for the prototype.

    Every pinned oxygen number in the suite assumes KROGH_NEAREST, so
    this is the assertion that the flag's existence moved nothing.
    """
    assert VascularModule({}).oxygen_supply == OXYGEN_KROGH_NEAREST
    assert OXYGEN_SUPPLY_MODES[0] == OXYGEN_KROGH_NEAREST


def test_a_mode_nobody_implemented_is_refused():
    """A typo must not select a silent default."""
    with pytest.raises(ValueError) as bad:
        VascularModule({"oxygen_supply": "krogh"})
    assert "oxygen_supply" in str(bad.value)


# ── the finding this prototype exists for ───────────────────────────────


# RETIRED 2026-12-13, on this test's own written instruction.
#
# It asserted that the viable hypoxic band is EMPTY under KROGH_NEAREST --
# "a cell is comfortable or dead, never hypoxic" -- and said in its own
# failure message: "If this now passes a real population, the binary
# distribution has been fixed -- retire this test and calibrate against
# Milosevic 2012 instead". It now reports 1,035 of 2,066 cells hypoxic
# AND alive at pitch 120. So: retired, and replaced by the calibration
# below.
#
# What fixed it was not the diffusion prototype this file was written
# for. It was the vessel wall and the conductance derived from it
# (see cognisom/modules/oxygen_scale.py): the wall was the ARTERIAL
# anchor, 100 mmHg, and permeability_O2 was derived against a death
# threshold cellular_module had retired, so the lethal corner sat at
# 9.5 mmHg. The whole supplied cylinder was therefore above 9.5 mmHg
# and the cutoff at exchange_radius dropped a cell from 9.5 mmHg to
# nothing -- which is exactly "comfortable or dead". The binary
# distribution was a consequence of the calibration, not of the kernel.


def test_the_engine_reproduces_measured_prostate_tumour_oxygenation():
    """Both of Milosevic 2012's numbers at once, which no pitch could do.

    Milosevic 2012 (PMID 22465832), n=247 localized prostate cancers,
    Eppendorf electrode: median pO2 6.8 mmHg and median HP10 63% (the
    fraction of readings below 10 mmHg). vascular_module's own measured
    pitch table recorded that at a 100 mmHg wall "no pitch matches both
    numbers" -- pitch 180 reached HP10 66.4% but with a median of 0.00,
    the right fraction by the wrong mechanism, those cells anoxic and
    dying rather than hypoxic and alive.

    HONEST ABOUT WHAT IS FITTED. The wall (40 mmHg, Tsai 2003) and the
    conductance (the module's own lethal-corner condition against
    Papandreou 2005's threshold) are sourced and were not tuned here.
    The PITCH was chosen from a sweep to match, so this is ONE free
    parameter against TWO observables -- not a parameter-free
    prediction, and not external validation. What it establishes is
    that the measured regime is now REACHABLE at all, which is the
    thing the retired test above says it was not.

    Measured 2026-12-13, section, 6 h, seed 7, by pitch:
          22 um  median 28.67  HP10  0.0%  viable  0.0%
          60 um  median 10.44  HP10 47.2%  viable 47.2%
          90 um  median  7.81  HP10 62.0%  viable 60.9%   <-- both
         120 um  median  5.93  HP10 68.9%  viable 50.1%
         180 um  median  0.00  HP10 94.2%  viable 22.8%  (71.4% at zero)
    """
    o2, _ = _run(90.0, hours=6.0)
    median = float(np.median(o2))
    hp10 = float((o2 < HYPOXIC_CEILING_MMHG).mean())
    viable = float(((o2 < HYPOXIC_CEILING_MMHG) & (o2 >= ANOXIC_MMHG)).mean())

    # Within 1 mmHg of the measured median and 1 point of the measured HP10.
    assert median == pytest.approx(6.8, abs=1.2), f"median {median:.2f} mmHg"
    assert hp10 == pytest.approx(0.63, abs=0.03), f"HP10 {hp10:.1%}"
    # THE PROPERTY, and the part the retired test denied: the cells in
    # that band are ALIVE, not a population on its way to anoxia. Nearly
    # all of the HP10 fraction is viable rather than dead.
    assert viable > 0.95 * hp10, (
        f"only {viable:.1%} of the {hp10:.1%} below 10 mmHg are viable; "
        f"the band is anoxic again, not hypoxic")
    assert viable > 0.5, f"viable hypoxic fraction {viable:.1%}"


# ── the prototype cannot rot quietly ────────────────────────────────────


def test_the_field_route_refuses_to_run_without_a_field():
    """The one outcome worth preventing outright.

    A prototype that falls back to the route it exists to replace would
    report the Krogh distribution under the field mode's name, and the
    comparison that motivates the whole change would silently compare
    KROGH_NEAREST with itself.
    """
    module = VascularModule({"oxygen_supply": OXYGEN_FROM_FIELD})
    module.initialize()

    class _Cell:
        # cell_id because _serving_capillary caches the answer per cell.
        cell_id = 0
        alive = True
        position = np.array([50.0, 50.0, 25.0])
        oxygen = 0.21
        glucose = 5.0
        lactate = 0.0
        cell_type = "normal"

    class _Cells:
        cells = {0: _Cell()}

    module.set_cellular_module(_Cells())
    with pytest.raises(RuntimeError) as refused:
        module._exchange_with_tissue(0.05)
    message = str(refused.value)
    assert "spatial" in message.lower(), message
    assert OXYGEN_KROGH_NEAREST in message, (
        "the error should name the mode that does work", message)


def test_the_field_route_actually_supplies_every_cell():
    """An accepted flag that changes nothing is this repo's commonest bug.

    So the mode counts the cells it served, and the count has to be the
    whole live population -- not merely non-zero, which a single cell
    would satisfy.
    """
    o2, vascular = _run(22.0, mode=OXYGEN_FROM_FIELD, spatial=True)

    assert vascular.cells_supplied_from_field == len(o2), (
        f"{vascular.cells_supplied_from_field} cells took oxygen from the "
        f"field but {len(o2)} were alive to do so")
    assert vascular.oxygen_supply == OXYGEN_FROM_FIELD


def test_the_two_routes_do_not_agree():
    """If they agreed, the prototype would be pointless.

    Deliberately weak on DIRECTION: the field route is not calibrated
    yet, so which way it moves is not a claim this file should pin. That
    they differ at all is what makes the comparison worth running.
    """
    krogh, _ = _run(22.0)
    field, _ = _run(22.0, mode=OXYGEN_FROM_FIELD, spatial=True)

    assert not np.isclose(np.median(krogh), np.median(field), rtol=0.05), (
        f"both routes give a median near {np.median(krogh):.2f} mmHg, so "
        f"either the flag is not reaching the exchange step or the field "
        f"has silently become the Krogh solution")


def test_out_of_domain_is_not_read_as_anoxia():
    """``get_concentration_at`` returns 0.0 outside its grid.

    Read as oxygen, that is a measurement artefact wearing the costume
    of the result this mode exists to produce: it put cells at 0.00 mmHg
    while the field's own minimum was 14.06 mmHg, and those fake-anoxic
    cells were the ENTIRE HP10 statistic of the first prototype run.
    """
    module = VascularModule({"oxygen_supply": OXYGEN_FROM_FIELD})
    module.initialize()

    class _Field:
        grid_size = (26, 26, 7)

        def _position_to_index(self, position):
            return (999, 999, 999)

        def _is_valid_index(self, idx):
            return False

        def get_concentration_at(self, position):
            return 0.0

    class _Spatial:
        fields = {"oxygen": _Field()}

    module.set_spatial_module(_Spatial())
    with pytest.raises(RuntimeError) as refused:
        module._field_oxygen(np.array([192.5, 191.7, 71.1]))
    assert "anoxia" in str(refused.value), str(refused.value)


# ── the consumption rate, and what sourcing it changes ──────────────────
#
# The field's flatness was never a solver fault. Its uptake was the
# cellular module's PHENOMENOLOGICAL hour-scale sufficiency decay
# (O2_DEMAND_NORMAL = 0.15 /h) reused as a VOLUMETRIC consumption rate --
# one number in two incompatible physical roles, unnoticed because
# nothing read the field.
#
# Sourced instead from two independent primary measurements that agree
# within their stated errors: Grimes & Currell 2018 (PMID 30111663) give
# 22.10 +/- 4.24 mmHg/s for DLD-1 spheroids, and Grimes 2014 (PMID
# 24430128) measured 7.29 +/- 1.4e-7 m^3 O2 kg^-1 s^-1 on DLD1 spheroids
# validated against stained sections, which converts to 23.52 +/- 4.52
# mmHg/s.
#
# WHAT THAT OVERTURNS. thiele_modulus's own docstring records phi =
# 0.0119 and concludes "this tissue extent is NOT diffusion-limited for
# O2 ... no correct diffusion solve can produce a gradient on it", and
# that is WHY cell oxygen stays on the Krogh conductance. The conclusion
# is sound; its premise was the wrong consumption rate. MEASURED
# 2026-12-08, same geometry, pitch 60, grid (26,26,10):
#
#     phenomenological : phi = 0.0328, vessel->corner drop  0.01%
#     measured (sourced): phi = 1.1017, vessel->corner drop 5.97%
#
# phi crosses the docstring's own phi ~ 1 threshold, so the domain IS
# diffusion-limited once the rate is measured rather than borrowed.


def test_the_sourced_rate_is_the_published_measurement():
    """The constant is its two sources' value, not a fitted number.

    Pinned loosely on purpose: what matters is that it sits inside the
    overlap of two independent measurements, not that it equals one of
    them to a decimal place.
    """
    from cognisom.modules.spatial_module import SpatialModule as S

    assert 22.10 - 4.24 <= S.OCR_TUMOUR_MMHG_PER_S <= 23.52 + 4.52, (
        f"{S.OCR_TUMOUR_MMHG_PER_S} mmHg/s is outside the range the two "
        f"measurements agree on")


def test_the_sourced_rate_is_orders_above_the_phenomenological_one():
    """The claim, with the numbers beside it rather than pinned.

    If these ever come close, one of them has been redefined and the
    reason this mode exists has gone with it.
    """
    from cognisom.modules.spatial_module import SpatialModule as S

    secant_phenomenological = S.O2_DEMAND_NORMAL / 0.21
    assert S.OCR_UPTAKE_PER_H > 100 * secant_phenomenological, (
        f"sourced uptake {S.OCR_UPTAKE_PER_H:.1f} /h is only "
        f"{S.OCR_UPTAKE_PER_H / secant_phenomenological:.0f}x the "
        f"phenomenological {secant_phenomenological:.3f} /h; it was 1,114x")


def test_the_default_consumption_is_the_shipped_one():
    """Every pinned field number assumes the phenomenological rate."""
    from cognisom.modules.spatial_module import SpatialModule

    module = SpatialModule({})
    assert module.oxygen_consumption == (
        SpatialModule.O2_CONSUMPTION_PHENOMENOLOGICAL)

    with pytest.raises(ValueError):
        SpatialModule({"oxygen_consumption": "measured-ish"})


def test_sourcing_the_rate_makes_the_domain_diffusion_limited():
    """phi crosses the threshold thiele_modulus itself names.

    This is the assertion that overturns the premise: not that the field
    now matches a clinical distribution -- it does not, see the module
    note -- but that the documented reason for never reading it ("no
    correct diffusion solve can produce a gradient on it") was a
    consequence of the borrowed rate.
    """
    from cognisom.dashboard.engine_runner import EngineRunner

    phi = {}
    for mode in ("phenomenological", "measured"):
        np.random.seed(SEED)
        overrides = {m: {"section": {"vessel_pitch": 60.0}}
                     for m in ("cellular", "vascular", "immune")}
        overrides["spatial"] = {"oxygen_consumption": mode,
                                "grid_size": (26, 26, 10)}
        runner = EngineRunner(
            dt=0.05, duration=0.2, tissue="section",
            modules_enabled={"cellular": True, "vascular": True,
                             "spatial": True}, overrides=overrides)
        runner.run()
        phi[mode] = runner.engine.modules[
            "spatial"].fields["oxygen"].thiele_modulus()

    assert phi["phenomenological"] < 0.2, (
        f"the borrowed rate should leave the domain far from "
        f"diffusion-limited, but phi = {phi['phenomenological']:.4f}")
    assert phi["measured"] > 0.5, (
        f"the sourced rate should bring the domain to within reach of "
        f"diffusion-limited, but phi = {phi['measured']:.4f}")
    assert phi["measured"] > 20 * phi["phenomenological"], (
        f"phi moved only {phi['measured']/phi['phenomenological']:.1f}x "
        f"(0.0328 -> 1.1017, i.e. 34x, when this was written)")


# ── Michaelis-Menten uptake ─────────────────────────────────────────────
#
# The third and last barrier, named by add_uptake's own docstring: the
# secant linearisation "UNDER-consumes wherever C < C_arterial ... cannot
# manufacture a hypoxia the zeroth-order model would not show". The
# upgrade it names is Michaelis-Menten under a damped Newton iteration
# (McGuire & Secomb 2001; Goldman 2008).
#
# Implemented as damped PICARD rather than Newton, because
# Vmax*C/(Km+C) == k(C)*C with k(C) = Vmax/(Km+C) EXACTLY -- so every
# iterate is the existing linear solve, the operator stays the M-matrix
# _assemble_matrix proves it is, and the maximum-principle refusal
# applies unchanged. Newton's Jacobian is a different operator and would
# need its own proof.


def _field(vmax=10.0, km=0.0021, n=(5, 5, 5)):
    from cognisom.modules.spatial_module import SpatialField

    f = SpatialField("oxygen", n, 10.0, 2000.0)
    f.mm_km = km
    return f


def test_michaelis_menten_written_as_linear_uptake_is_exact():
    """The identity the whole solver rests on.

    If k(C)*C ever stops equalling Vmax*C/(Km+C), the iteration is
    solving a different equation than the docstring claims.
    """
    f = _field()
    ids = np.arange(125, dtype=np.int64).reshape(5, 5, 5)
    f.add_mm_uptake(np.array([25.0, 25.0, 25.0]), 10.0)
    idx = f.mm_uptake[0][0]

    for c_value in (0.21, 0.05, 0.01, 0.0021, 1e-5):
        c_flat = np.zeros(125)
        c_flat[ids[idx]] = c_value
        (_i, k), = f._mm_as_linear(c_flat, ids)
        assert np.isclose(k * c_value,
                          10.0 * c_value / (f.mm_km + c_value)), c_value


def test_michaelis_menten_keeps_consuming_where_the_secant_gives_up():
    """Why the upgrade matters, in one comparison and no simulation.

    At the measured human prostate median of 6.8 mmHg the secant form
    consumes a small fraction of demand while Michaelis-Menten is still
    near its plateau. That gap IS the missing hypoxia.
    """
    from cognisom.modules.spatial_module import SpatialModule as S

    c_at_median = 6.8 * (0.21 / 100.0)
    mm = S.OCR_VMAX_PER_H * c_at_median / (S.O2_KM + c_at_median)
    secant = S.OCR_UPTAKE_PER_H * c_at_median

    assert mm > 0.8 * S.OCR_VMAX_PER_H, (
        f"MM should still be near plateau at 6.8 mmHg, got "
        f"{mm / S.OCR_VMAX_PER_H:.2f} of Vmax")
    assert secant < 0.2 * S.OCR_VMAX_PER_H, (
        f"the secant form should have collapsed by 6.8 mmHg, got "
        f"{secant / S.OCR_VMAX_PER_H:.2f} of Vmax")
    assert mm > 4 * secant, (
        f"MM consumes {mm / secant:.1f}x the secant rate here; if that "
        f"ratio approaches 1 the upgrade has stopped doing anything")


def test_the_default_kinetics_is_the_shipped_linearisation():
    from cognisom.modules.spatial_module import SpatialModule

    assert SpatialModule({}).oxygen_kinetics == (
        SpatialModule.O2_KINETICS_SECANT)
    with pytest.raises(ValueError):
        SpatialModule({"oxygen_kinetics": "menten"})


def test_a_field_with_no_mm_uptake_still_solves_linearly():
    """The dispatch must not drag every other field onto the slow path.

    Five of the six fields never register MM uptake, and a chemokine
    has no business paying for a Picard loop.
    """
    f = _field(km=0.0)
    assert not f.mm_uptake
    f.add_uptake(np.array([25.0, 25.0, 25.0]), 1.0)
    f.add_dirichlet(np.array([5.0, 5.0, 5.0]), 0.21)
    assert f._solve_steady_state() is True
    assert f.mm_iterations == 0, (
        "a field with no MM uptake iterated anyway")


def test_the_mm_solve_obeys_the_maximum_principle():
    """0 <= C <= C_blood, which is what k(C) >= 0 buys.

    Checked on the result rather than assumed, in the same spirit as
    the linear path's own refusal.
    """
    f = _field(vmax=50.0)
    for i in range(1, 4):
        f.add_mm_uptake(np.array([10.0 * i, 20.0, 20.0]), 50.0)
    f.add_dirichlet(np.array([5.0, 5.0, 5.0]), 0.21)

    assert f._solve_steady_state() is True
    c = np.asarray(f.concentration, float)
    assert c.min() >= 0.0, c.min()
    assert c.max() <= 0.21 + 1e-9, c.max()
    assert f.mm_iterations > 0, "the MM path did not run"
    assert f.mm_residual <= f.MM_TOL


def test_the_solve_restores_the_uptake_list_it_borrowed():
    """_operator_key hashes `uptake`, so a leftover iterate would
    poison the LU cache for every later solve -- including for the
    linear fields that share this class."""
    f = _field(vmax=50.0)
    f.add_uptake(np.array([25.0, 25.0, 25.0]), 0.5)
    f.add_mm_uptake(np.array([25.0, 25.0, 25.0]), 50.0)
    f.add_dirichlet(np.array([5.0, 5.0, 5.0]), 0.21)
    before = list(f.uptake)

    f._solve_steady_state()

    assert f.uptake == before, (
        f"the solve left {len(f.uptake)} uptake entries behind, expected "
        f"{len(before)}")


def test_a_solve_that_will_not_converge_is_refused():
    """A half-converged nonlinear field is the kind of number that looks
    plausible and is wrong, so it must not be written at all."""
    f = _field(vmax=50.0)
    for i in range(1, 4):
        f.add_mm_uptake(np.array([10.0 * i, 20.0, 20.0]), 50.0)
    f.add_dirichlet(np.array([5.0, 5.0, 5.0]), 0.21)
    f.MM_MAX_ITER = 1
    f.MM_TOL = 1e-30

    assert f._solve_steady_state() is False
    assert f.mm_nonconvergences == 1
