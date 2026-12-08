"""The Michaelis-Menten iteration must not be truncated by its own cap.

``_solve_steady_state_mm`` refuses a half-converged field rather than
writing it, which is right: a partly-converged nonlinear field is
exactly the kind of number that looks plausible and is wrong. But a
refusal is only honest if the iteration was given room to converge, and
``MM_MAX_ITER = 60`` was not room.

MEASURED 2026-12-08. The iteration count rises with the domain, because
the anoxic front sits further from the boundary that pins it:

    grid          voxels   iters to 1e-6 at damping 0.6 / 0.8 / 1.0
    (26, 26,  7)   4,732          16 /  11 /   8
    (62, 62,  3)  11,532          67 /  51 /  41
    (62, 62,  7)  26,908          68 /  52 /  42

At a cap of 60 the 620 um block -- the geometry a realistic lesion needs
-- came back at residual 2.8e-6 and was REFUSED, then dropped onto
explicit sub-stepping which applies a few percent of the transport. A
solve that converges at 67 was being discarded for want of seven
iterations. All three damping values reach the SAME fixed point (medians
agreeing to 0.01 mmHg), so damping buys speed rather than a different
answer; 0.6 is kept for the anoxic-front stability the module records.

The cap is a safety net against a field that will NOT converge, not a
budget for one that will, and raising it costs nothing when the solve
converges early. What is pinned here is that property -- the cap does
not decide the answer, a warm start cannot change it, and a field that
genuinely will not converge is still refused.

ALSO PINNED: that the residual is measured against a COPY. The linear
solve writes into ``concentration`` in place, so a view of it would
alias the previous iterate and make the residual identically zero -- a
convergence test that cannot fail. Today the array is float32 and the
float64 widening copies anyway, so the bug is latent; the guard here is
what keeps it latent if the field is ever stored in float64.
"""

from __future__ import annotations

import numpy as np
import pytest

from cognisom.modules.spatial_module import SpatialField, SpatialModule

RESOLUTION = 10.0
ARTERIAL = 0.21
#: One 10 um cell in a 10 um voxel: pi/6, the packing an occupied voxel
#: actually has. Not a guess -- measured on the shipped section, where
#: 1,812 of 1,926 occupied voxels hold exactly one cell.
VOXEL_FRACTION = np.pi / 6.0
#: The cap this file exists to be about. Hard-coded rather than read
#: from the class so that raising the cap cannot quietly satisfy the
#: test that the cap is not the limiter.
OLD_CAP = 60
MMHG = 100.0 / ARTERIAL


def _block(nx, ny, nz, occupancy=0.40, seed=7):
    """A block with vessels pinned on its two in-plane margins.

    The geometry the engine's own margin-vessel block has, reduced to a
    field so a solver test does not pay for a whole simulation.
    """
    field = SpatialField(name="oxygen", grid_size=(nx, ny, nz),
                         resolution=RESOLUTION, diffusion_coeff=2000.0)
    field.mm_km = SpatialModule.O2_KM
    vmax = SpatialModule.OCR_VMAX_PER_H * VOXEL_FRACTION
    for j in range(ny):
        for k in range(nz):
            for i in (0, nx - 1):
                field.add_dirichlet(
                    np.array([(i + 0.5) * RESOLUTION, (j + 0.5) * RESOLUTION,
                              (k + 0.5) * RESOLUTION]), ARTERIAL)
    rng = np.random.default_rng(seed)
    total = nx * ny * nz
    for flat in rng.choice(total, size=int(occupancy * total), replace=False):
        i, j, k = np.unravel_index(flat, (nx, ny, nz))
        field.add_mm_uptake(
            np.array([(i + 0.5) * RESOLUTION, (j + 0.5) * RESOLUTION,
                      (k + 0.5) * RESOLUTION]), vmax)
    return field


def _concentration(field):
    return np.array(field.concentration, dtype=np.float64).ravel()


# ── the cap is not the limiter ───────────────────────────────────────

def test_a_solve_that_needs_more_than_sixty_iterations_converges():
    """The case the old cap refused.

    Deliberately asserts the iteration count is ABOVE the old cap: if a
    future change makes this geometry converge in fewer, the test is no
    longer exercising the truncation it exists to guard, and should fail
    rather than pass vacuously.
    """
    field = _block(62, 62, 3)
    assert field.MM_MAX_ITER > OLD_CAP, (
        f"MM_MAX_ITER is back at {field.MM_MAX_ITER}; the 620 um block "
        f"needs about 67 iterations and will be refused again")

    converged = field._solve_steady_state_mm()
    assert converged, (
        f"the 620 um block did not converge in {field.MM_MAX_ITER} "
        f"iterations (residual {field.mm_residual:.3g})")
    assert field.mm_iterations > OLD_CAP, (
        f"this geometry converged in {field.mm_iterations} iterations, at or "
        f"below the old cap of {OLD_CAP}. The test is then not covering the "
        f"truncation it was written for -- find a geometry that is, or "
        f"retire the claim.")
    assert field.mm_nonconvergences == 0


def test_the_block_that_needs_the_higher_cap_really_is_hypoxic():
    """Guards that the geometry above is the one the claim is about.

    A block whose field never leaves the arterial level would converge
    in a couple of iterations and prove nothing, so pin that this one
    actually develops a deep gradient.
    """
    field = _block(62, 62, 3)
    assert field._solve_steady_state_mm()
    mmhg = _concentration(field) * MMHG
    assert mmhg.min() < 10.0, (
        f"the block's lowest voxel is {mmhg.min():.1f} mmHg, so there is no "
        f"anoxic front for the iteration to resolve and the iteration count "
        f"is not measuring what this file claims")
    assert mmhg.max() > 90.0, "the vessels should still be near arterial"


# ── a warm start is an optimisation, never an answer ─────────────────

def test_the_warm_start_cannot_change_the_answer():
    """Warm and cold starts land on the same fixed point."""
    cold = _block(26, 26, 7)
    assert cold._solve_steady_state_mm()
    from_cold = _concentration(cold)

    warm = _block(26, 26, 7)
    # prime it with a plausible previous field, then solve: the solver
    # should start from what is already in `concentration`
    warm.concentration[...] = np.float32(ARTERIAL * 0.5)
    assert warm._solve_steady_state_mm()
    from_warm = _concentration(warm)

    assert np.allclose(from_cold, from_warm, atol=1e-6 * ARTERIAL), (
        f"warm and cold starts disagree by up to "
        f"{np.max(np.abs(from_cold - from_warm)) * MMHG:.3g} mmHg; a start "
        f"value is not allowed to pick the answer")


def test_a_warm_start_that_is_out_of_bounds_is_not_used():
    """A field above arterial is not a state this solver could produce.

    Starting from one would begin the iteration outside the maximum
    principle's own bound, so it is rejected and the cold start is used.
    """
    field = _block(26, 26, 7)
    field.concentration[...] = np.float32(ARTERIAL * 5.0)
    assert field._solve_steady_state_mm()
    assert field.mm_warm_restarts == 0, (
        "an out-of-bounds field should be rejected as a warm start before "
        "it is attempted, not attempted and then counted as a restart")
    mmhg = _concentration(field) * MMHG
    assert mmhg.max() <= ARTERIAL * MMHG * (1.0 + 1e-6), (
        f"the solved field exceeds arterial ({mmhg.max():.2f} mmHg), so the "
        f"out-of-bounds start leaked into the answer")


def test_a_rescued_warm_start_is_not_counted_as_a_nonconvergence():
    """A warm start that fails and is rescued produced no bad field.

    Forced by giving the iteration a cap that the warm attempt cannot
    meet, so the cold retry is the one that succeeds.
    """
    field = _block(26, 26, 7)
    assert field._solve_steady_state_mm()          # leaves a warm field
    baseline = field.mm_nonconvergences

    calls = {"n": 0}
    real = field._mm_picard

    def fail_first(start):
        calls["n"] += 1
        if calls["n"] == 1:
            field.mm_residual = 1.0
            return False
        return real(start)

    field._mm_picard = fail_first
    assert field._solve_steady_state_mm(), "the cold retry should have run"
    assert calls["n"] == 2, (
        f"expected a warm attempt then a cold retry, got {calls['n']} calls")
    assert field.mm_warm_restarts == 1
    assert field.mm_nonconvergences == baseline, (
        "a warm start that was rescued by the cold start must not be "
        "recorded as a non-convergence of the field")


def test_a_field_that_will_not_converge_is_still_refused():
    """The cap is higher, not gone."""
    field = _block(62, 62, 3)
    field.MM_MAX_ITER = 2
    assert not field._solve_steady_state_mm(), (
        "two iterations cannot converge this block, and writing the iterate "
        "anyway is the failure this refusal exists to prevent")
    assert field.mm_nonconvergences == 1, (
        "a genuine non-convergence must be counted exactly once, after the "
        "cold retry has also failed")


# ── the residual is measured against a copy, not a view ──────────────

def test_the_residual_is_measured_against_a_copy_not_a_view():
    """The guard on a latent aliasing bug.

    The linear solve writes into ``concentration`` IN PLACE. If the
    iterate were read as a view of that array, ``before`` would alias it
    and every residual would be exactly zero, so the solver would report
    success on its second iteration with an unconverged field. float32
    storage hides this today because widening to float64 copies; this
    test removes that accident by storing the field in float64, which is
    an ordinary thing to want in a solver.
    """
    field = _block(26, 26, 7)
    field.concentration = field.concentration.astype(np.float64)
    assert field._solve_steady_state_mm()
    assert field.mm_iterations > 3, (
        f"the solve reported convergence after {field.mm_iterations} "
        f"iterations on a float64 field. That is the aliasing signature: "
        f"the residual is being measured against the same buffer the solve "
        f"just wrote, so it is identically zero and the convergence test "
        f"cannot fail.")
    assert field.mm_residual <= field.MM_TOL

    reference = _block(26, 26, 7)
    assert reference._solve_steady_state_mm()
    assert np.allclose(_concentration(field), _concentration(reference),
                       atol=1e-5 * ARTERIAL), (
        "the float64 field solved to a different answer than the float32 "
        "one, which means storage precision is changing the physics")
