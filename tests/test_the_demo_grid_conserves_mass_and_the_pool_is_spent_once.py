"""The demo engine's diffusion must honour dt and conserve mass, and its
ribosome pool must be spent once per step rather than once per gene.

Three defects lived in ``cognisom/engine/py/``, all of the same family: a
quantity was *computed* and then not *used*.

  * ``spatial/grid.py::diffuse_field`` REPLACED an over-limit time step with
    a stable one instead of sub-cycling, so the caller's ``dt`` did nothing.
    Measured before the fix: ``dt=0.0005`` h and ``dt=24`` h returned
    BYTE-IDENTICAL arrays, both leaving a 1000-unit point source at
    ``centre=500.0`` -- one stable sub-step's worth of spreading, whatever
    was asked for.

  * the same function computed the interior with ``np.roll``, which WRAPS
    (a periodic boundary), and then OVERWROTE the six faces with copies of
    their neighbours (a Neumann boundary, applied by assignment). Measured
    before the fix: a field loaded on the index-0 face lost 83.3% of its
    mass in a SINGLE call (1000.0 -> 166.667), and an interior blob grew
    past its initial mass by the fourth call (1000.0 -> 1000.627 by the
    fifth).

  * ``intracellular.py::translate`` read ``Ribosome.is_translating`` to size
    the free pool, and NOTHING in the repository ever set it True. Each
    species therefore saw all 100 ribosomes. Measured before the fix: 700
    ribosome-slots committed across one step of the shipped 7-gene model
    against a pool of 100 -- exactly ``n_species x pool``.

These tests pin the PROPERTIES (mass is conserved; dt matters; the pool
bounds the step) and quote the measured numbers beside them, so one
recalibration cannot invalidate a dozen pinned values.

Nothing in the product path imports either module: ``grid.py``'s only
importers are ``engine/py/live_visualizer.py`` and
``examples/spatial/oxygen_diffusion.py``. The dashboard builds
``SpatialModule``, so the product diffuses through ``SpatialField.update``
in ``cognisom/modules/spatial_module.py``; ``cognisom/gpu/diffusion.py`` is
a GPU stand-in that ``GPUOrchestrator._patch_spatial`` installs over that,
and only when ``config.use_gpu`` is set. These are demo-tree fixes, which is
exactly why no test caught any of the three.
"""
from __future__ import annotations

import ast
import inspect
import logging
import re
import textwrap

import numpy as np
import pytest

from cognisom.engine.py.spatial.grid import (
    GridConfig,
    SpatialGrid,
    _no_flux_laplacian,
)
from cognisom.modules.spatial_module import SpatialField


SIZE = (12, 12, 12)
RESOLUTION = 10.0
#: The value a 1000-unit point source relaxes to once it fills a 12^3 box.
UNIFORM = 1000.0 / (12 ** 3)      # 0.578704


@pytest.fixture
def grid():
    return SpatialGrid(config=GridConfig(size=SIZE, resolution=RESOLUTION))


def _point_source(value: float = 1000.0) -> np.ndarray:
    field = np.zeros(SIZE, dtype=float)
    field[6, 6, 6] = value
    return field


def _face_load(total: float = 1000.0) -> np.ndarray:
    """All the material on the index-0 face -- the case that lost 83.3%."""
    field = np.zeros(SIZE, dtype=float)
    field[0, :, :] = total / (SIZE[1] * SIZE[2])
    return field


def _code_of(obj) -> str:
    """Executable source only: no comments, no docstrings.

    A substring check cannot otherwise tell a call from the prose recording
    its removal. The docstrings under review name every construct that was
    taken out -- including the literal "1/6" when explaining the product
    solver's old instability -- so a filter that drops only ``#`` lines
    still matches the obituary. ``ast.unparse`` of a tree with docstrings
    removed leaves exactly the code, which is the only place a duplicated
    constant could actually change behaviour.

    Dropping docstrings means a constant hidden in one is not reported. That
    is the right trade: a number in prose is a claim, not a policy, and the
    claims are audited elsewhere in this file.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef,
                                 ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# ── Mass ────────────────────────────────────────────────────────────────

class TestMassIsConserved:
    """With no source and no sink, diffusion moves material; it makes none."""

    def test_an_interior_blob_keeps_its_mass_over_many_calls(self, grid):
        field = _point_source()
        for call in range(1, 11):
            field = grid.diffuse_field(field, grid.config.D_oxygen, 0.001)
            assert field.sum() == pytest.approx(1000.0, rel=1e-12), (
                f"mass moved on call {call}: {field.sum()!r}. Before the fix "
                f"this reached 1000.627 by the fifth call, because the "
                f"Neumann faces were applied by overwriting after a periodic "
                f"update."
            )

    def test_a_field_loaded_on_the_index_zero_face_keeps_its_mass(self, grid):
        """The dramatic case: ``field_new[0] = field_new[1]`` threw the whole
        loaded face away. 1000.0 -> 166.667 in one call, 83.3% destroyed."""
        field = _face_load()
        assert field.sum() == pytest.approx(1000.0, rel=1e-12)

        after_one = grid.diffuse_field(field, grid.config.D_oxygen, 0.001)
        assert after_one.sum() == pytest.approx(1000.0, rel=1e-12), (
            f"the index-0 face lost mass: {after_one.sum()!r}. The old code "
            f"returned 166.667 here."
        )
        # And it is not a fluke of the first call.
        for _ in range(5):
            after_one = grid.diffuse_field(
                after_one, grid.config.D_oxygen, 0.001)
        assert after_one.sum() == pytest.approx(1000.0, rel=1e-12)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    @pytest.mark.parametrize("end", ["low", "high"])
    def test_every_face_is_no_flux_not_just_the_first(self, grid, axis, end):
        """All six faces, both ends of all three axes -- the old overwrite hit
        each one, so a test of a single face would have passed on three of
        the six."""
        field = np.zeros(SIZE, dtype=float)
        index = 0 if end == "low" else -1
        slicer = [slice(None)] * 3
        slicer[axis] = index
        field[tuple(slicer)] = 1000.0 / (SIZE[0] * SIZE[1])

        out = grid.diffuse_field(field, grid.config.D_oxygen, 0.001)

        assert out.sum() == pytest.approx(field.sum(), rel=1e-12), (
            f"axis {axis} {end} face leaks")

    def test_the_laplacian_itself_sums_to_zero(self):
        """The property underneath all of the above: an edge-padded stencil
        telescopes to zero over the domain, so the update cannot change the
        total no matter what coefficient it is given."""
        rng = np.random.default_rng(0)
        field = rng.random(SIZE) * 50.0
        assert _no_flux_laplacian(field).sum() == pytest.approx(0.0, abs=1e-9)

    def test_a_uniform_field_is_a_fixed_point(self, grid):
        """A flat field has no gradient, so nothing should move -- including
        at the boundary, where the old code's face copies were invisible
        precisely because it was tested (if at all) on flat fields."""
        field = np.full(SIZE, 0.21, dtype=float)
        out = grid.diffuse_field(field, grid.config.D_oxygen, 0.001)
        np.testing.assert_allclose(out, field, rtol=0, atol=1e-12)


# ── dt ──────────────────────────────────────────────────────────────────

class TestTheTimeStepIsHonoured:

    def test_a_shorter_step_diffuses_less_than_a_longer_one(self, grid):
        """The defect in one assertion. Both of these used to return
        centre=500.0 exactly."""
        short = grid.diffuse_field(_point_source(), grid.config.D_oxygen, 1e-5)
        longer = grid.diffuse_field(_point_source(), grid.config.D_oxygen, 1e-4)

        assert short[6, 6, 6] > longer[6, 6, 6], (
            f"a 10x longer step did not spread the source further: "
            f"{short[6, 6, 6]!r} vs {longer[6, 6, 6]!r}")

    def test_the_peak_falls_monotonically_as_the_step_grows(self, grid):
        peaks = [
            grid.diffuse_field(_point_source(), grid.config.D_oxygen, dt)[6, 6, 6]
            for dt in (1e-5, 5e-5, 1e-4, 5e-4)
        ]
        assert peaks == sorted(peaks, reverse=True), (
            f"peak did not fall monotonically with dt: {peaks!r}")

    def test_no_two_distinct_steps_return_an_identical_array(self, grid):
        """The shape of the old bug: every dt collapsed onto one answer. Held
        below the sub-step cap, where each dt is represented exactly."""
        results = {
            dt: grid.diffuse_field(_point_source(), grid.config.D_oxygen, dt)
            for dt in (1e-5, 2e-5, 4e-5, 8e-5)
        }
        pairs = [(a, b) for a in results for b in results if a < b]
        for a, b in pairs:
            assert not np.array_equal(results[a], results[b]), (
                f"dt={a} and dt={b} returned byte-identical fields, which is "
                f"the defect this file exists to prevent")

    def test_a_long_step_reaches_equilibrium_rather_than_standing_still(
            self, grid):
        """Large steps DO agree with one another -- but at the equilibrium
        value, not at the old centre=500.0.

        This is the distinction that matters: before the fix they agreed
        because dt was discarded, leaving a barely-spread source. Now they
        agree because the box has equilibrated. Uniform is 1000/12^3 =
        0.5787.

        Be exact about the timescale, because an earlier draft of this
        docstring said "well under a second" and that is wrong. The box is
        12 * 10 um = 120 um across, so L^2/(6D) = 14400/12000 = 1.2 s at
        D=2000 um^2/s -- already over a second. What makes the assertion
        pass is that the sub-step cap supplies
        ``MAX_SUBSTEPS * CFL_LIMIT_3D * CFL_SAFETY * dx^2 / D`` = 3.84 s of
        transport, about 3x the diffusion time. That is a real margin but
        not an unlimited one: halving MAX_SUBSTEPS to 256 would leave 1.92 s
        and the spread assertion below would start to bite.
        ::test_the_owner_still_holds_the_values_this_relies_on pins the cap
        for exactly that reason.
        """
        out = grid.diffuse_field(_point_source(), grid.config.D_oxygen, 24.0)

        assert out[6, 6, 6] == pytest.approx(UNIFORM, rel=0.01), (
            f"a 24 h step did not reach equilibrium: {out[6, 6, 6]!r}")
        assert out[6, 6, 6] < 1.0, (
            f"centre is {out[6, 6, 6]!r}; the old code left it at 500.0")
        spread = out.max() - out.min()
        assert spread < 0.05 * UNIFORM, (
            f"field is not close to flat after 24 h: spread {spread!r}")

    def test_an_over_limit_step_says_so_instead_of_silently_truncating(
            self, grid, caplog):
        """The honest degradation: the sub-step cap is real, and a call that
        hits it warns rather than quietly advancing less time."""
        with caplog.at_level(logging.WARNING,
                             logger="cognisom.engine.py.spatial.grid"):
            grid.diffuse_field(_point_source(), grid.config.D_oxygen, 24.0)

        assert any("under-diffused" in r.message for r in caplog.records), (
            "a step far beyond the sub-step cap produced no warning")

    def test_a_step_within_the_cap_is_silent(self, grid, caplog):
        with caplog.at_level(logging.WARNING,
                             logger="cognisom.engine.py.spatial.grid"):
            grid.diffuse_field(_point_source(), grid.config.D_oxygen, 1e-5)

        assert not [r for r in caplog.records if "under-diffused" in r.message]

    def test_the_warning_fires_once_per_grid_not_once_per_call(
            self, grid, caplog):
        """Whether the cap binds is fixed by D, dx and dt, so an unguarded
        warning repeats for the length of the run rather than telling you
        anything new.

        Both reference solvers rate-limit this exact warning --
        ``_under_diffused_warned`` in gpu/diffusion.py ("the point gets made
        once, not 240 times a run") and ``_cfl_warned`` in SpatialField ("a
        warning that fires where it does not matter is not free: it teaches
        the reader to scroll past the ones that do"). The shipped
        ``dt=0.01`` h is over the cap for oxygen AND glucose, so without a
        guard ``examples/spatial/oxygen_diffusion.py``'s 1000-step loop
        emits thousands of identical lines.
        """
        with caplog.at_level(logging.WARNING,
                             logger="cognisom.engine.py.spatial.grid"):
            for _ in range(5):
                grid.diffuse_field(
                    _point_source(), grid.config.D_oxygen, 24.0)

        warned = [r for r in caplog.records if "under-diffused" in r.message]
        assert len(warned) == 1, (
            f"{len(warned)} under-diffusion warnings from 5 calls; it must "
            f"be rate-limited per grid as both reference solvers are")

    def test_each_grid_gets_its_own_warning(self, caplog):
        """Per-grid, like SpatialField's per-instance flag -- not a module
        global that silences every later grid in the process."""
        with caplog.at_level(logging.WARNING,
                             logger="cognisom.engine.py.spatial.grid"):
            for _ in range(2):
                fresh = SpatialGrid(
                    config=GridConfig(size=SIZE, resolution=RESOLUTION))
                fresh.diffuse_field(
                    _point_source(), fresh.config.D_oxygen, 24.0)

        warned = [r for r in caplog.records if "under-diffused" in r.message]
        assert len(warned) == 2, (
            f"expected one warning per grid, got {len(warned)}")


class TestAnEmptyFieldIsNotDiffused:
    """An all-zero field is an exact fixed point: there is no source or sink
    term in ``diffuse_field``, so sub-stepping it returns zeros expensively.

    This is pinned because the fix originally omitted the guard and so spent
    half of every ``step_diffusion`` diffusing provably-zero fields -- the
    same waste SpatialField's own comment records having removed, naming the
    cytokine field "driven by nobody". ``SpatialGrid.__init__`` allocates
    ``cytokines`` and ``growth_factors`` as zeros and neither shipped caller
    secretes into them.
    """

    def test_an_all_zero_field_returns_zeros(self, grid):
        """The result, which is the same with or without the shortcut --
        see the next test for whether the shortcut is actually taken."""
        empty = np.zeros(SIZE, dtype=float)
        out = grid.diffuse_field(empty, grid.config.D_oxygen, 24.0)
        np.testing.assert_array_equal(out, empty)

    def test_no_laplacian_is_evaluated_for_an_empty_field(
            self, grid, monkeypatch):
        """Count the stencil evaluations, because the RESULT cannot tell you
        whether the work was skipped: zeros diffuse to zeros either way.

        Without this, a test named "...without sub-stepping" would pass on
        code that sub-steps 512 times -- a name asserting a property its
        body cannot detect, which is the exact defect family this file is
        about.
        """
        import cognisom.engine.py.spatial.grid as grid_module

        calls = []
        real = grid_module._no_flux_laplacian
        monkeypatch.setattr(
            grid_module, "_no_flux_laplacian",
            lambda f: (calls.append(1), real(f))[1])

        grid.diffuse_field(np.zeros(SIZE, dtype=float),
                           grid.config.D_oxygen, 24.0)
        assert calls == [], (
            f"{len(calls)} Laplacian evaluations on an all-zero field; the "
            f"short-circuit is not being taken")

        # And the counter really does count, so the assertion above is not
        # vacuous: a populated field must drive it.
        grid.diffuse_field(_point_source(), grid.config.D_oxygen, 1e-5)
        assert calls, "the monkeypatched counter never fired at all"

    def test_an_all_zero_field_does_not_warn_about_under_diffusion(
            self, grid, caplog):
        """A warning about a field with nothing in it is the false alarm
        this repo has chased before."""
        with caplog.at_level(logging.WARNING,
                             logger="cognisom.engine.py.spatial.grid"):
            grid.diffuse_field(np.zeros(SIZE, dtype=float),
                               grid.config.D_oxygen, 24.0)

        assert not [r for r in caplog.records if "under-diffused" in r.message]

    def test_the_guard_is_emptiness_not_flatness(self, grid):
        """A NON-zero uniform field is also a fixed point, but it must reach
        that answer through the solver rather than through the shortcut --
        otherwise the guard would be hiding whether the stencil is correct
        at the boundary, which is the thing under test."""
        flat = np.full(SIZE, 0.21, dtype=float)
        out = grid.diffuse_field(flat, grid.config.D_oxygen, 1e-4)
        np.testing.assert_allclose(out, flat, rtol=0, atol=1e-12)
        assert out is not flat

    def test_a_single_nonzero_voxel_is_still_diffused(self, grid):
        """The guard must not swallow a field that has any content at all."""
        field = np.zeros(SIZE, dtype=float)
        field[6, 6, 6] = 1.0
        out = grid.diffuse_field(field, grid.config.D_oxygen, 1e-4)
        assert out[6, 6, 6] < 1.0, "a populated field was short-circuited"
        assert out.sum() == pytest.approx(1.0, rel=1e-12)

    def test_step_diffusion_leaves_the_undriven_fields_alone(self, grid):
        """End to end: the two fields nobody secretes into stay zero, and
        the two that carry something still move."""
        oxygen_before = grid.oxygen.copy()
        grid.step_diffusion(0.01)

        assert not grid.cytokines.any()
        assert not grid.growth_factors.any()
        # Oxygen starts uniform, so it is a fixed point too -- but a
        # non-empty one, so it went through the solver.
        np.testing.assert_allclose(
            grid.oxygen, oxygen_before, rtol=0, atol=1e-6)

    def test_a_zero_step_and_a_zero_coefficient_change_nothing(self, grid):
        field = _point_source()
        np.testing.assert_array_equal(
            grid.diffuse_field(field, grid.config.D_oxygen, 0.0), field)
        np.testing.assert_array_equal(
            grid.diffuse_field(field, 0.0, 0.01), field)

    def test_the_input_field_is_not_mutated(self, grid):
        field = _point_source()
        before = field.copy()
        grid.diffuse_field(field, grid.config.D_oxygen, 1e-4)
        np.testing.assert_array_equal(field, before)


# ── Stability ───────────────────────────────────────────────────────────

class TestTheSchemeStaysStable:

    def test_the_field_never_goes_negative(self, grid):
        """An explicit scheme run past its CFL limit oscillates, and a
        non-negativity clamp then turns the oscillation into mass creation --
        which is how gpu/diffusion.py's twin of this bug produced 12x mass
        per call. Nothing here should need a clamp."""
        field = _point_source()
        for _ in range(40):
            field = grid.diffuse_field(field, grid.config.D_oxygen, 1e-4)
            assert field.min() >= -1e-12, f"went negative: {field.min()!r}"

    def test_the_peak_never_rises(self, grid):
        """Diffusion is a smoothing operator: the maximum cannot grow."""
        field = _point_source()
        peak = field.max()
        for _ in range(20):
            field = grid.diffuse_field(field, grid.config.D_oxygen, 1e-4)
            assert field.max() <= peak + 1e-12, (
                f"peak rose from {peak!r} to {field.max()!r}")
            peak = field.max()


# ── The CFL policy has exactly one owner ────────────────────────────────

class TestTheStabilityPolicyIsNotDuplicated:
    """Why this is pinned: ``grid.py`` sat wrong for as long as it did
    *because* it carried its own copy of the stability rule while the real
    solver's copy was fixed. A second copy is the defect, not the symptom --
    and the branch that originally proposed a fix here reintroduced one.
    """

    def test_the_grid_reads_the_constants_from_spatial_field(self):
        code = _code_of(SpatialGrid.diffuse_field)
        for name in ("CFL_LIMIT_3D", "CFL_SAFETY", "MAX_SUBSTEPS",
                     "SECONDS_PER_HOUR"):
            assert f"SpatialField.{name}" in code, (
                f"diffuse_field does not read SpatialField.{name}; if it has "
                f"its own copy of the stability policy the two solvers will "
                f"drift apart again")

    def test_it_states_no_stability_constant_of_its_own(self):
        code = _code_of(SpatialGrid.diffuse_field)
        forbidden = (
            r"1\s*/\s*6",
            r"1\.0\s*/\s*6",
            r"6\s*\*\s*D",          # the old dt_stable = dx**2 / (6 * D)
            r"\b3600\b",            # SECONDS_PER_HOUR, restated
            r"\b512\b",             # MAX_SUBSTEPS, restated
            r"\b0\.9\b",            # CFL_SAFETY, restated
        )
        for pattern in forbidden:
            assert not re.search(pattern, code), (
                f"diffuse_field restates a stability constant matching "
                f"{pattern!r}; SpatialField owns these")

    def test_the_owner_still_holds_the_values_this_relies_on(self):
        """Pinned beside the claim, not in place of it: if SpatialField
        retunes, this fails and names what moved rather than silently
        changing the demo grid's behaviour."""
        assert SpatialField.CFL_LIMIT_3D == pytest.approx(1.0 / 6.0)
        assert SpatialField.CFL_SAFETY == pytest.approx(0.9)
        assert SpatialField.MAX_SUBSTEPS == 512
        assert SpatialField.SECONDS_PER_HOUR == 3600.0

    def test_the_stencil_matches_the_product_solver_shape(self):
        """Both must be the UNSCALED 7-point Laplacian, or the shared
        coefficient means different things in the two files."""
        from cognisom.gpu.diffusion import _laplacian_cpu

        rng = np.random.default_rng(1)
        field = rng.random((8, 8, 8)) * 10.0
        mine = _no_flux_laplacian(field)
        theirs = _laplacian_cpu(field)
        # They differ at the boundary by construction (no-flux vs frozen),
        # but the interior -- where both are defined -- must agree exactly.
        np.testing.assert_allclose(
            mine[1:-1, 1:-1, 1:-1], theirs[1:-1, 1:-1, 1:-1],
            rtol=0, atol=1e-12)


# ── The ribosome pool ───────────────────────────────────────────────────

def _model_with_every_gene_transcribed(copies: int):
    """Put ``copies`` transcripts of every gene in the cytoplasm.

    The shipped transcription rates are small enough that a bare step leaves
    one mRNA species, so nothing competes and the defect is invisible --
    which is the other reason it survived.
    """
    from cognisom.engine.py.intracellular import (
        IntracellularModel, Organelle, mRNA)

    model = IntracellularModel()
    for name, gene in model.genes.items():
        model.mrnas[name] = mRNA(
            gene_name=name,
            sequence_length=gene.sequence_length,
            copy_number=copies,
            location=Organelle.CYTOPLASM,
        )
    model.metabolites["ATP"] = 1e12
    model.metabolites["amino_acids"] = 1e12
    return model


class TestTheRibosomePoolIsSpentOncePerStep:

    @pytest.mark.parametrize("copies", [5, 20, 50, 200, 1000])
    def test_a_step_never_commits_more_ribosomes_than_the_pool_holds(
            self, copies):
        """The defect in one assertion.

        Measured before the fix on the shipped 7-gene model: 700 committed
        against a pool of 100, for every load from 200 transcripts up --
        exactly ``n_species x pool``, so it grew without bound as genes were
        added. It first exceeded the pool at about 15 transcripts a species.
        """
        model = _model_with_every_gene_transcribed(copies)
        pool = len(model.ribosomes)

        model.release_ribosomes()
        committed = 0
        for name in list(model.mrnas):
            free = sum(1 for r in model.ribosomes if not r.is_translating)
            committed += min(model.mrnas[name].copy_number, free)
            model.translate(name, dt=0.01)

        assert committed <= pool, (
            f"{committed} ribosomes committed in one step against a pool of "
            f"{pool} ({committed / pool:.1f}x). Each species saw the whole "
            f"pool because nothing claimed it.")

    def test_the_declared_state_is_actually_written(self):
        """``is_translating`` was read to size the pool and set nowhere in
        the repository -- a field that only ever reads False."""
        model = _model_with_every_gene_transcribed(50)
        assert not any(r.is_translating for r in model.ribosomes)

        model.release_ribosomes()
        model.translate(next(iter(model.mrnas)), dt=0.01)

        assert any(r.is_translating for r in model.ribosomes), (
            "translate() claimed no ribosome, so the next species in this "
            "step will see the pool as untouched")

    def test_a_later_species_in_the_same_step_sees_a_smaller_pool(self):
        model = _model_with_every_gene_transcribed(30)
        model.release_ribosomes()

        seen = []
        for name in list(model.mrnas):
            seen.append(sum(1 for r in model.ribosomes if not r.is_translating))
            model.translate(name, dt=0.01)

        assert seen == sorted(seen, reverse=True), (
            f"the free pool did not shrink across the step: {seen!r}")
        assert len(set(seen)) > 1, (
            f"every species saw the same free count {seen!r}; before the fix "
            f"this was [100] * 7")

    def test_step_releases_the_pool_so_translation_continues(self):
        """The pool is consumable now, so a step that did not release it
        would stall after the first -- the failure mode the fix must not
        introduce."""
        model = _model_with_every_gene_transcribed(50)

        totals = []
        for _ in range(6):
            model.step(dt=0.01)
            totals.append(sum(p.copy_number for p in model.proteins.values()))

        assert totals[-1] > 0, "no protein was made at all"
        assert totals[-1] > totals[0], (
            f"protein stopped accumulating across steps: {totals!r}; the pool "
            f"is not being released")

    def test_the_pool_size_is_unchanged_by_this_fix(self):
        """Guard against the tempting second change.

        ``self.num_ribosomes = 10000`` is assigned and never read; the pool
        that exists is the 100-element list. Those two numbers disagree, and
        the unread one carries the "typical mammalian cell" comment -- so
        "fixing" the accounting by adopting 10000 raises the cap 100x on no
        evidence. A pool size needs a source; this fix changes no count.
        """
        from cognisom.engine.py.intracellular import IntracellularModel

        model = IntracellularModel()
        assert len(model.ribosomes) == 100, (
            "the ribosome pool changed size; that is a separate, "
            "source-requiring decision from making the accounting honest")

    def test_releasing_is_what_frees_them_not_time_passing(self):
        model = _model_with_every_gene_transcribed(1000)
        model.release_ribosomes()
        for name in list(model.mrnas):
            model.translate(name, dt=0.01)
        assert sum(1 for r in model.ribosomes if not r.is_translating) == 0

        model.release_ribosomes()
        assert all(not r.is_translating for r in model.ribosomes)
        assert all(r.current_mrna is None for r in model.ribosomes)
