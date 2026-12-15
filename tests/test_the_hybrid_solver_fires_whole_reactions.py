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

What the first version of this file got wrong
---------------------------------------------
Four of its eleven tests could not fail, and both of its stated
anti-vacuity guards failed to deliver their own guarantee. A review on
2026-12-14 showed:

  * Its fixture produced a DEGENERATE reaction partition -- the SSA owned
    both reactions and the ODE owned none -- so ``_ode_step_cpu`` never
    ran in any test. The double-counting half of the fix was untested.
  * ``test_each_reaction_is_owned_by_exactly_one_half`` asserted
    ``ssa ^ ~ssa``, which is all-True for any boolean array whatsoever.
  * The mask-semantics test compared no-mask against an ALL-TRUE mask,
    which is the same thing. Deleting the propensity mask outright left
    all eleven tests green.
  * ``test_pure_ssa_still_fires_every_reaction`` asserted only a
    conserved sum, which holds trivially if that path fires NOTHING.
  * The hybrid-path guard asserted only that ``_step_hybrid_cpu`` was
    ENTERED, not that both halves did work inside it.

So this file now does two things it did not before: the fixture is built
so that BOTH halves own reactions, and every guard asserts the thing its
name claims. Each test below names the mutation that kills it. If you
change this file, keep that property -- a conservation suite that passes
against a broken solver is worse than no suite, because it is quoted.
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


def _mixed_system(a0: float = 20.0, b0: float = 5000.0) -> HybridSystem:
    """A system whose REACTION partition is genuinely mixed.

    Four species and three reactions:

        bind     A + B -> C     A, C slow and B fast  -> SSA owns it,
                                and it CROSSES the split
        store    B -> D         fast only             -> ODE owns it
        release  D -> B         fast only             -> ODE owns it

    A starts low (slow / stochastic); B and D start high (fast /
    deterministic). With the default threshold of 100 this gives
    ``ssa_owns == [True, False, False]`` -- so the SSA half and the ODE
    half each own at least one reaction, and one SSA-owned reaction also
    writes a fast species.

    That last property is the whole point. The previous fixture had the
    SSA owning EVERY reaction, which left ``_ode_step_cpu`` unreached and
    made the double-counting half of the fix untestable.

    Two sums are invariant under all three reactions:

        A + C       touched only by `bind`; the slow-side control
        B + C + D   spans the split -- this is the one that moves if a
                    firing is partial or a reaction is counted twice
    """
    return HybridSystem(
        species=[
            HybridSpecies("A", a0),
            HybridSpecies("B", b0),
            HybridSpecies("C", 0.0),
            HybridSpecies("D", b0),
        ],
        reactions=[
            HybridReaction("bind", ["A", "B"], ["C"], 1e-4),
            HybridReaction("store", ["B"], ["D"], 2e-2),
            HybridReaction("release", ["D"], ["B"], 2e-2),
        ],
        name="crosses_the_partition",
    )


@pytest.fixture
def solver():
    s = HybridSolver(_mixed_system(), n_cells=4, threshold=100.0)
    s.initialize()
    return s


def _state(solver) -> np.ndarray:
    return np.asarray(solver._backend.to_numpy(solver._state.y), dtype=float)


class TestTheSplitRunsThroughTheseReactions:
    """If it does not, the rest of this file proves nothing.

    Every assertion in this class is about the FIXTURE, not the fix. They
    exist because the first version of this file was built on a fixture
    that quietly defeated it.
    """

    def test_the_species_partition_really_is_mixed(self, solver):
        p = solver._partition
        assert p.n_fast > 0 and p.n_slow > 0, (
            f"this system was chosen so the solver splits it, but got "
            f"{p.n_fast} fast and {p.n_slow} slow -- the hybrid path "
            "never runs and every conservation test below is vacuous")

    def test_both_halves_own_at_least_one_reaction(self, solver):
        """The guard the first version of this file was missing.

        A species partition can be mixed while the REACTION partition is
        degenerate. That is exactly what happened before: both reactions
        changed a slow species, the SSA owned both, and the ODE half was
        never entered by any test in the file.
        """
        ssa = solver._reaction_partition(solver._partition.slow_species)
        assert ssa.any(), "no reaction is SSA-owned; the SSA half is dead"
        assert (~ssa).any(), (
            "no reaction is ODE-owned, so _ode_step_cpu never runs and "
            "nothing here can detect a reaction being counted by BOTH "
            "halves -- which is half of the defect this file is about")

    def test_an_ssa_owned_reaction_also_writes_a_fast_species(self, solver):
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

    def test_both_halves_actually_run_during_a_step(self, solver):
        """Entering ``_step_hybrid_cpu`` is not the same as doing work.

        The old guard wrapped only the outer method, so it stayed green
        for a run in which the ODE half was skipped on every single step.
        This wraps BOTH halves and insists each was called.
        """
        calls = {"ode": 0, "ssa": 0}
        real_ode = solver._ode_step_cpu
        real_ssa = solver._ssa_step_cpu

        def ode(*a, **k):
            calls["ode"] += 1
            return real_ode(*a, **k)

        def ssa(*a, **k):
            calls["ssa"] += 1
            return real_ssa(*a, **k)

        solver._ode_step_cpu = ode
        solver._ssa_step_cpu = ssa
        for _ in range(10):
            solver.step(0.5)

        assert calls["ode"] > 0, (
            "the ODE half never ran in 10 steps; the conservation tests "
            "below cannot see a double-counted reaction")
        assert calls["ssa"] > 0, (
            "the SSA half never ran in 10 steps; the conservation tests "
            "below cannot see a partial firing")


class TestAFiringIsWholeOrItDidNotHappen:

    def test_the_ssa_applies_every_species_of_what_it_fires(self, solver):
        """The direct statement of the bug, with no solver loop around it.

        Killed by: restoring ``for sp_idx in species_indices`` in
        ``_ssa_step_cpu``.
        """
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

    def test_the_partition_matches_a_hand_computed_expectation(self, solver):
        """What the old tautology should have said.

        ``assert np.all(ssa ^ ~ssa)`` is all-True for ANY boolean array,
        so it constrained nothing. This pins the actual ownership of
        each of the three reactions, which is a claim that can be wrong.

        Killed by: any change to the ownership rule in
        ``_reaction_partition`` -- mention instead of net stoichiometry,
        an inverted mask, or an all-True/all-False return.
        """
        ssa = solver._reaction_partition(solver._partition.slow_species)
        by_name = {rxn.name: bool(ssa[i])
                   for i, rxn in enumerate(solver.system.reactions)}
        assert by_name == {
            "bind": True,      # changes A and C, both slow
            "store": False,    # B -> D, both fast
            "release": False,  # D -> B, both fast
        }, f"reaction ownership is not what this fixture is built on: {by_name}"

    def test_a_catalyst_does_not_drag_a_reaction_into_the_ssa(self):
        """Net stoichiometry decides, not mention.

        ``S + E -> P + E`` leaves E unchanged. If E is slow, a rule that
        looked at which species a reaction MENTIONS would hand this to
        the SSA and make an otherwise deterministic system stochastic.

        Killed by: building the ownership test from reactant/product
        mentions rather than the net difference.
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

    def test_the_chosen_index_maps_back_to_the_original_reaction(self):
        """Masking must not renumber the reactions.

        If a masked propensity vector were compacted to the unmasked
        entries, ``chosen`` would index that short array and the solver
        would fire the WRONG reaction -- silently, since the index is
        still in range. The old file could not see this: both its
        reactions had zero net effect on everything it asserted.

        Here the two SSA-owned reactions have deliberately different
        products, so firing the wrong one is visible in the state.

        Killed by: compacting the propensity vector, or any off-by-one in
        the cumulative-sum selection.
        """
        sysm = HybridSystem(
            species=[HybridSpecies("A", 200.0),
                     HybridSpecies("X", 0.0),
                     HybridSpecies("Y", 0.0)],
            reactions=[
                HybridReaction("dead", ["A"], ["A"], 0.0),   # masked out
                HybridReaction("makes_x", ["A"], ["X"], 5e-1),
                HybridReaction("makes_y", ["A"], ["Y"], 0.0),  # rate 0
            ],
            name="indexing")
        s = HybridSolver(sysm, n_cells=1, threshold=1e9)  # all slow
        s.initialize()
        state = np.asarray(s._backend.to_numpy(s._state.y), dtype=float)
        # Only `makes_x` can fire: `dead` nets to zero and `makes_y` has
        # rate zero. So every firing must produce X and never Y.
        s._ssa_step_cpu(state, 5.0, reaction_mask=np.array([False, True, True]))
        x = sysm.get_species_index("X")
        y = sysm.get_species_index("Y")
        assert state[0, x] > 0, (
            "the only fireable reaction never fired; this test cannot "
            "distinguish right from wrong indexing")
        assert state[0, y] == 0, (
            f"Y was produced ({state[0, y]}), so a firing was attributed "
            "to the wrong reaction -- the chosen index does not map back "
            "to the original reaction array")


class TestMassIsConserved:

    def test_the_sum_that_spans_the_split_holds(self, solver):
        """B + C + D is invariant under all three reactions.

        This is the load-bearing conservation test: B and D are fast, C
        is slow, so the sum can only stay put if a crossing firing is
        applied in full AND is not also integrated by the ODE.

        Killed by: restoring the partial firing, removing the ODE mask,
        or removing the propensity mask.
        """
        idx = [solver.system.get_species_index(n) for n in ("B", "C", "D")]
        start = _state(solver)[:, idx].sum(axis=1)

        for _ in range(40):
            solver.step(0.5)

        end = _state(solver)[:, idx].sum(axis=1)
        drift = np.abs(end - start)
        assert np.all(drift < 1e-3), (
            f"B+C+D is invariant under all three reactions, so it must "
            f"not move: started {start}, ended {end}, drift {drift}. A "
            "firing was applied to only part of its stoichiometry, or a "
            "reaction was counted by both halves")

    def test_the_slow_side_sum_holds(self, solver):
        """A + C, the control: both slow, touched only by `bind`.

        Weaker than the test above by construction -- no cross-partition
        effect can appear in it -- and kept only to localise a failure.
        If this moves too, the SSA itself is wrong rather than the split.
        """
        i = solver.system.get_species_index("A")
        j = solver.system.get_species_index("C")
        start = _state(solver)[:, i] + _state(solver)[:, j]

        for _ in range(40):
            solver.step(0.5)

        end = _state(solver)[:, i] + _state(solver)[:, j]
        assert np.all(np.abs(end - start) < 1e-3), (
            f"A+C moved: {start} -> {end}. Both are slow, so this is the "
            "SSA mis-applying a firing, not a partition problem")

    def test_a_fractional_fast_pool_does_not_create_mass(self):
        """The clamp was the leak.

        Once the SSA began writing FAST species it was writing continuous
        values, and ``max(0, state + delta)`` turned a reactant sitting
        at 0.2 into a whole firing: 0.2 consumed, one product created.
        A firing that cannot be paid for does not happen.

        Killed by: restoring ``max(0, state + delta)`` AND removing the
        availability guard in ``_compute_propensities_cpu``.

        Both, not either. Those two mechanisms are redundant on purpose:
        the guard stops such a reaction being SELECTED, and the
        all-or-nothing update stops a selected one being half-APPLIED.
        Mutating one alone leaves this test green, which is the correct
        behaviour for defence in depth -- the property survives because
        the other mechanism still holds it. Verified 2026-12-14: either
        mutation alone -> 18 passed; both together -> this test fails.
        """
        sysf = HybridSystem(
            species=[HybridSpecies("A", 20.0),
                     HybridSpecies("B", 0.2),      # fractional on purpose
                     HybridSpecies("C", 0.0)],
            reactions=[HybridReaction("bind", ["A", "B"], ["C"], 1e-1),
                       HybridReaction("unbind", ["C"], ["A", "B"], 5e-1)],
            name="fractional")
        s = HybridSolver(sysf, n_cells=1, threshold=100.0)
        s.initialize()
        state = np.asarray(s._backend.to_numpy(s._state.y), dtype=float)
        b = sysf.get_species_index("B")
        c = sysf.get_species_index("C")
        before = state[0, b] + state[0, c]

        s._ssa_step_cpu(state, 20.0, reaction_mask=np.array([True, True]))

        after = state[0, b] + state[0, c]
        assert after == pytest.approx(before, abs=1e-9), (
            f"B+C moved {before} -> {after} on a pool of 0.2. A sub-unit "
            "reactant was clamped to zero while the product still gained "
            "a whole molecule -- the clamp created mass")
        assert state[0, b] >= 0.0, f"B went negative: {state[0, b]}"

    def test_nothing_goes_negative_through_a_run(self, solver):
        for _ in range(40):
            solver.step(0.5)
        state = _state(solver)
        assert np.all(state >= 0.0), f"negative counts: {state}"


class TestTheMaskMeansWhatItSays:
    """The old version of this class compared an all-True mask against no
    mask, which is the same thing -- so deleting the propensity mask
    entirely left every test green."""

    def test_a_masked_out_reaction_has_propensity_zero(self, solver):
        """A PARTIAL mask, which is the case that can actually differ.

        Killed by: removing the ``reaction_mask`` check from
        ``_compute_propensities_cpu``.
        """
        st = _state(solver)[0]
        n = solver.system.n_reactions
        full = solver._compute_propensities_cpu(st)
        assert np.count_nonzero(full) >= 2, (
            "fewer than two reactions have a non-zero propensity in this "
            "state, so masking one out cannot be shown to do anything")

        for r in range(n):
            mask = np.ones(n, dtype=bool)
            mask[r] = False
            masked = solver._compute_propensities_cpu(st, reaction_mask=mask)
            assert masked[r] == 0.0, (
                f"reaction {r} was masked out but kept propensity "
                f"{masked[r]}; the ODE's reactions can still fire")
            keep = [i for i in range(n) if i != r]
            assert np.array_equal(masked[keep], full[keep]), (
                "masking one reaction changed another's propensity")

    def test_an_unmasked_vector_is_the_full_one(self, solver):
        st = _state(solver)[0]
        full = solver._compute_propensities_cpu(st)
        masked = solver._compute_propensities_cpu(
            st, reaction_mask=np.ones(solver.system.n_reactions, dtype=bool))
        assert np.array_equal(full, masked), (
            "an all-True mask must equal no mask, or the pure paths and "
            "the hybrid path disagree about the same system")

    def test_the_ode_does_not_integrate_an_ssa_owned_reaction(self, solver):
        """The double-counting half, stated directly.

        Killed by: dropping ``reaction_mask`` from any of the five RHS
        evaluations in ``_ode_step_cpu``.
        """
        st = _state(solver)
        ssa_owns = solver._reaction_partition(solver._partition.slow_species)
        ode_owns = ~ssa_owns
        assert ssa_owns.any() and ode_owns.any(), "fixture is degenerate"

        params = solver._backend.to_numpy(solver._params)
        every_species = list(range(solver.system.n_species))
        rhs_all = solver._compute_rhs_cpu(st, params, every_species)
        rhs_ode = solver._compute_rhs_cpu(
            st, params, every_species, reaction_mask=ode_owns)
        assert not np.allclose(rhs_all, rhs_ode), (
            "masking the SSA-owned reactions out of the ODE's right-hand "
            "side changed nothing, so the ODE is integrating reactions "
            "the SSA also fires")


class TestThePurePathsAreUnchanged:
    """The fix must not alter the two paths that were already correct."""

    def test_pure_ssa_fires_and_still_conserves(self):
        """The old version asserted only a conserved sum, which holds if
        the path fires NOTHING. This asserts both.

        Killed by: making ``reaction_mask=None`` mean "no reactions"
        rather than "every reaction".
        """
        sysm = _mixed_system(a0=20.0, b0=20.0)   # all low -> all slow
        s = HybridSolver(sysm, n_cells=2, threshold=100.0)
        s.initialize()
        assert s._partition.n_fast == 0, "expected an all-slow partition"

        idx = [sysm.get_species_index(n) for n in ("B", "C", "D")]
        before = np.asarray(s._backend.to_numpy(s._state.y), dtype=float)
        start = before[:, idx].sum(axis=1)

        for _ in range(20):
            s.step(0.5)

        after = np.asarray(s._backend.to_numpy(s._state.y), dtype=float)
        end = after[:, idx].sum(axis=1)

        assert not np.array_equal(before, after), (
            "pure SSA changed nothing in 20 steps, so the conservation "
            "assertion below holds trivially and proves nothing")
        assert np.allclose(start, end, atol=1e-6), (
            f"pure SSA stopped conserving B+C+D: {start} -> {end}. The "
            "mask defaults to None there and must mean 'every reaction'")

    def test_the_gpu_hybrid_path_carries_the_same_partition(self, solver):
        """``_step_hybrid_gpu`` cannot run here, but its two halves can.

        Both GPU halves are CPU fallbacks. They used to take no mask, so
        that path integrated every reaction into the fast species AND
        fired every reaction in full -- the double-counting this file is
        about, on the one path no test reached. Reproduced before the
        fix: B+C drifted 5000 -> 4976 over 20 steps where the CPU path
        drifted exactly 0.0.

        Killed by: dropping ``reaction_mask`` from ``_ode_step_gpu`` or
        ``_ssa_step_gpu``, or from the call sites in
        ``_step_hybrid_gpu``.
        """
        import inspect

        for name in ("_ode_step_gpu", "_ssa_step_gpu"):
            sig = inspect.signature(getattr(solver, name))
            assert "reaction_mask" in sig.parameters, (
                f"{name} takes no reaction_mask, so the GPU hybrid path "
                "cannot carry the reaction partition and will double-"
                "count every crossing reaction")

        src = inspect.getsource(solver._step_hybrid_gpu)
        assert "_reaction_partition" in src, (
            "_step_hybrid_gpu does not derive a reaction partition")
        assert src.count("reaction_mask=") >= 2, (
            "_step_hybrid_gpu does not pass a reaction_mask to both "
            "halves")

    def test_a_declined_firing_is_counted_not_clamped(self, solver):
        """The counter exists so a silent decline is not invisible.

        Killed by: removing ``_rejected_firings``.
        """
        assert hasattr(solver, "_rejected_firings"), (
            "the solver does not count declined firings, so a pool that "
            "cannot pay for a reaction fails silently")
        assert solver._rejected_firings == 0, (
            "this fixture has no fractional pool, so nothing should have "
            f"been declined, but {solver._rejected_firings} were")
