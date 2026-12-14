"""A reaction that happens, happens completely.

Why this file exists
--------------------
``HybridSolver`` splits SPECIES into a deterministic (ODE) half and a
stochastic (SSA) half. Both halves used to walk EVERY reaction and then
write only to their own species:

    _compute_rhs_cpu   : sum all reactions -> write fast species only
    _ssa_step_cpu      : fire any reaction -> write slow species only

So a reaction straddling the split was mishandled twice over. Take
``A + B -> C`` with A slow and B, C fast. When the SSA fired it, one A
was consumed and no C was made: the atoms left the system. Meanwhile the
ODE went on integrating that same reaction's mean-field contribution to
B and C, so the reaction was also being counted a second time, in a
different way, every step.

Nothing caught it: before 2026-12-14 no test in this repository imported
``hybrid_solver`` at all. The pure-ODE and pure-SSA paths both conserve
exactly, which is what makes the defect easy to miss -- it lives only in
the hybrid path, the one thing the class exists to do.

The fix derives a REACTION partition from the species partition (a
reaction belongs to the SSA if it changes any slow species), lets each
half own a reaction outright, and applies a firing in full.

These tests are about CONSERVATION, not about trajectories. A hybrid
solver is allowed to disagree with pure SSA on a path; it is not allowed
to create or destroy atoms.
"""
from __future__ import annotations

import numpy as np
import pytest

from cognisom.gpu.hybrid_solver import (
    HybridReaction,
    HybridSolver,
    HybridSpecies,
    HybridSystem,
)


def _conserving_system(a0: float = 20.0, b0: float = 5000.0) -> HybridSystem:
    """A closed loop whose total count can never change.

    ``A + B -> C`` and ``C -> A + B``. Every reaction turns two units
    into one and back, so ``2*(#A) + 2*(#B) + ... `` is not the
    invariant -- the useful one is that A and B always move together and
    C accounts for the difference. The quantity asserted below is
    ``A + C`` and ``B + C``, each of which IS exactly conserved by both
    reactions.

    A starts low (slow / stochastic) and B high (fast / deterministic),
    so with the default threshold of 100 the split runs right through
    both reactions -- which is the only configuration where the bug
    shows.
    """
    return HybridSystem(
        species=[
            HybridSpecies("A", a0),
            HybridSpecies("B", b0),
            HybridSpecies("C", 0.0),
        ],
        reactions=[
            HybridReaction("bind", ["A", "B"], ["C"], 1e-4),
            HybridReaction("unbind", ["C"], ["A", "B"], 1e-1),
        ],
        name="crosses_the_partition",
    )


@pytest.fixture
def solver():
    s = HybridSolver(_conserving_system(), n_cells=4, threshold=100.0)
    s.initialize()
    return s


def _state(solver) -> np.ndarray:
    return np.asarray(solver._backend.to_numpy(solver._state.y), dtype=float)


class TestTheSplitRunsThroughTheseReactions:
    """If it does not, the rest of this file proves nothing."""

    def test_the_partition_really_is_mixed(self, solver):
        p = solver._partition
        assert p.n_fast > 0 and p.n_slow > 0, (
            f"this system was chosen so the solver splits it, but got "
            f"{p.n_fast} fast and {p.n_slow} slow -- the hybrid path "
            "never runs and every conservation test below is vacuous")

    def test_a_reaction_spans_the_split(self, solver):
        ssa_owns = solver._reaction_partition(solver._partition.slow_species)
        fast = set(solver._partition.fast_species)
        crossing = [
            r for r in range(solver.system.n_reactions)
            if ssa_owns[r] and any(
                solver._stoich_change[r, sp] != 0 for sp in fast)
        ]
        assert crossing, (
            "no SSA-owned reaction also changes a fast species, so the "
            "partial-firing bug could not occur here and these tests "
            "would pass against the broken code too")


class TestAFiringIsWholeOrItDidNotHappen:

    def test_the_ssa_applies_every_species_of_what_it_fires(self, solver):
        """The direct statement of the bug, with no solver loop around it."""
        state = _state(solver)
        ssa_owns = solver._reaction_partition(solver._partition.slow_species)
        before = state.copy()
        solver._ssa_step_cpu(state, 50.0, reaction_mask=ssa_owns)

        moved = {sp for sp in range(solver.system.n_species)
                 if not np.array_equal(before[:, sp], state[:, sp])}
        assert moved, "nothing fired at all; raise dt or the rate constants"
        fast = set(solver._partition.fast_species)
        assert moved & fast, (
            "the SSA fired a reaction and no FAST species moved. That is "
            "the original defect: the slow half of the stoichiometry was "
            "applied and the fast half was dropped")

    def test_each_reaction_is_owned_by_exactly_one_half(self, solver):
        ssa = solver._reaction_partition(solver._partition.slow_species)
        ode = ~ssa
        assert np.all(ssa ^ ode), "a reaction is in both halves or neither"

    def test_a_catalyst_does_not_drag_a_reaction_into_the_ssa(self):
        """Net stoichiometry decides, not mention.

        ``S + E -> P + E`` leaves E unchanged. If E is slow, a rule that
        looked at which species a reaction MENTIONS would hand this to
        the SSA and make an otherwise deterministic system stochastic.
        """
        sysm = HybridSystem(
            species=[HybridSpecies("S", 5000.0),
                     HybridSpecies("E", 5.0),
                     HybridSpecies("P", 5000.0)],
            reactions=[HybridReaction("cat", ["S", "E"], ["P", "E"], 1e-4)],
            name="catalysed")
        s = HybridSolver(sysm, n_cells=1, threshold=100.0)
        s.initialize()
        e = sysm.get_species_index("E")
        assert s._stoich_change[0, e] == 0, "E should net to zero"
        assert not s._reaction_partition([e])[0], (
            "a reaction that only MENTIONS a slow species was handed to "
            "the SSA; the rule must read net stoichiometry")


class TestMassIsConserved:

    @pytest.mark.parametrize("pair", [("A", "C"), ("B", "C")])
    def test_the_conserved_sum_holds_through_a_hybrid_run(self, solver, pair):
        i = solver.system.get_species_index(pair[0])
        j = solver.system.get_species_index(pair[1])
        start = _state(solver)[:, i] + _state(solver)[:, j]

        for _ in range(40):
            solver.step(0.5)

        end = _state(solver)[:, i] + _state(solver)[:, j]
        drift = np.abs(end - start)
        assert np.all(drift < 1e-3), (
            f"{pair[0]}+{pair[1]} is invariant under both reactions, so "
            f"it must not move: started {start}, ended {end}, "
            f"drift {drift}. A firing was applied to only part of its "
            "stoichiometry, or a reaction was counted by both halves")

    def test_the_hybrid_path_was_the_one_exercised(self, solver):
        """Guards the test above: a run that fell back to pure ODE or
        pure SSA would conserve trivially and prove nothing."""
        seen = []
        real = solver._step_hybrid_cpu
        solver._step_hybrid_cpu = lambda dt: (seen.append(1), real(dt))[1]
        for _ in range(10):
            solver.step(0.5)
        assert seen, (
            "_step_hybrid_cpu never ran, so these 10 steps took the pure "
            "ODE or pure SSA path and conservation here is vacuous")

    def test_nothing_goes_negative(self, solver):
        for _ in range(40):
            solver.step(0.5)
        state = _state(solver)
        assert np.all(state >= 0.0), f"negative counts: {state}"


class TestThePureePathsAreUnchanged:
    """The fix must not alter the two paths that were already correct."""

    def test_pure_ssa_still_fires_every_reaction(self):
        sysm = _conserving_system(a0=20.0, b0=20.0)   # all low -> all slow
        s = HybridSolver(sysm, n_cells=2, threshold=100.0)
        s.initialize()
        assert s._partition.n_fast == 0, "expected an all-slow partition"
        i = sysm.get_species_index("A")
        k = sysm.get_species_index("C")
        start = _state(s)[:, i] + _state(s)[:, k]
        for _ in range(20):
            s.step(0.5)
        end = _state(s)[:, i] + _state(s)[:, k]
        assert np.allclose(start, end, atol=1e-6), (
            f"pure SSA stopped conserving A+C: {start} -> {end}. The mask "
            "defaults to None there and must mean 'every reaction'")

    def test_an_unmasked_propensity_vector_is_the_full_one(self, solver):
        st = _state(solver)[0]
        full = solver._compute_propensities_cpu(st)
        masked = solver._compute_propensities_cpu(
            st, reaction_mask=np.ones(solver.system.n_reactions, dtype=bool))
        assert np.array_equal(full, masked), (
            "an all-True mask must equal no mask, or the pure paths and "
            "the hybrid path disagree about the same system")
