"""A contract suite that printed PASSED for checks it never ran.

``cognisom/validation/contract_v1.py`` advertised itself as "a stability
gate that must pass on CPU reference, single-GPU, and (later) multi-GPU
configurations". Run the way its own module docstring prescribed, with
one schema-valid cell and nothing else, it printed::

    Contract v1.0.0 [cpu]: PASSED (5/5 checks, 0.00s)
      [+] cell_state_schema: 1 cells validated OK
      [+] field_schema: No fields to validate (acceptable for cell-only runs)
      [+] coupling_rules: No event log available (ordering assumed correct)
      [+] mass_conservation: Metabolic consistency OK
      [+] deterministic_replay: No engine provided; replay test skipped

Three of those five measured nothing, and said so in their own message
while reporting ``passed=True``. FIVE such early returns existed
(field_schema, coupling_rules, mass_conservation, deterministic_replay,
gpu_cpu_parity); ``summary()`` derived its word from ``all_passed``,
which is ``all(c.passed for c in checks)``, so "I was given no data" and
"I checked and it was correct" were the same boolean. A sixth check,
``check_gpu_cpu_parity``, the only one that justified the file's stated
purpose, was never called by ``run_contract_suite`` at all -- hence 5/5
for a six-check suite.

Worse than the empty-input path: the vacuous pass was reachable WITH
real data. ``check_coupling_rules`` read each event's stage with
``e.get("type", "")``. The one dict-shaped event log in this repo
(``EngineRunner``, dashboard/engine_runner.py:1023) writes the keys
``time``, ``step``, ``event``, ``data`` -- no ``type``. So every event
became the empty string, matched none of the seven expected stages, and
a log with death ordered before diffusion inside one timestep reported
zero violations. The ``.get`` default turned a key mismatch into
agreement silently.

The file is DELETED rather than repaired, because it could not be
repaired by wiring it up:

* zero callers, anywhere. ``git grep`` over the index found only the
  file's own docstring and its own definitions; the only other copy on
  disk is under the gitignored ``build/lib/``.
* its engine interface describes no object in this repo.
  ``SimulationEngine`` has no ``cells``, no ``event_log`` and no
  ``spatial_module``, so all four accessors returned empty forever.
* the only real ``.cells`` container, ``CellularModule.cells``
  (modules/cellular_module.py:435), is a ``Dict[int, CellState]``.
  ``_get_engine_cells`` iterated it -- yielding int keys -- and called
  ``vars()`` on them, raising ``TypeError``.
* fed the other real event log, ``EventBus.event_log``
  (core/event_bus.py:136), which holds ``(event_type, data)`` tuples,
  ``check_coupling_rules`` raised ``AttributeError``.
* ``CELL_STATE_SCHEMA`` named 13 per-cell fields; ``position_x`` and its
  siblings appear nowhere else in the repo. The schema was invented, not
  measured off engine output -- and that is the residual harm in keeping
  the file even as a skip-everything suite: 550 lines that read as an
  authoritative description of state the engine does not produce.
* ``COUPLING_RULES``, the seven-rule constant the docstring called the
  contract, was declared and never read -- not even by
  ``check_coupling_rules``, which used a different local list.
* ``check_gpu_cpu_parity`` needs a second backend. The GPU box is
  terminated, so there is nothing to compare a CPU run against.

Making the five report SKIPPED would have produced a suite that prints
SKIPPED for every check, forever, that nobody reads. Deleting it is what
makes "nothing can print PASSED for a check that did not run" true here.

These tests reconstruct the removed rules locally and assert what they
returned, so the regression is demonstrated rather than asserted. No
engine is constructed, no simulation runs, no I/O beyond reading source
files.
"""
from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DELETED = REPO_ROOT / "cognisom" / "validation" / "contract_v1.py"

WHY_IT_WENT = (
    "cognisom/validation/contract_v1.py printed 'PASSED (5/5 checks)' while "
    "three of those five checks reported passed=True having measured nothing "
    "('ordering assumed correct', 'replay test skipped', 'No fields to "
    "validate'), and never called its sixth check at all. It had zero callers "
    "and could not be repaired by wiring: its accessors named attributes no "
    "engine in this repo has, and raised TypeError/AttributeError against the "
    "two real cell and event containers. If you are restoring it, make every "
    "check measure something first, and do not let a check that did not run "
    "contribute a True to all_passed."
)


# ── the absence, with the reason attached ────────────────────────────

def test_the_contract_v1_module_is_absent():
    assert not DELETED.exists(), WHY_IT_WENT


def test_no_copy_of_the_suite_survives_in_the_source_tree():
    """Tree-wide, so it cannot come back under a different package.

    ``build/`` is gitignored (.gitignore:67) and holds a stale copy that
    is not importable and does not count; ``venv/`` is the interpreter.
    """
    skip = {"build", "venv", ".venv", ".git", "node_modules", "__pycache__"}
    survivors = [
        p for p in REPO_ROOT.rglob("contract_v1.py")
        if not set(p.relative_to(REPO_ROOT).parts) & skip
    ]

    assert survivors == [], f"{survivors}: {WHY_IT_WENT}"


def test_it_cannot_be_imported_even_with_a_stale_pyc_in_place():
    """``cognisom/validation/__pycache__/contract_v1.cpython-3*.pyc``
    still exists -- it is an untracked build artefact. A cached bytecode
    file inside ``__pycache__`` is not importable without its source, so
    this must raise; the test exists because that is a property of the
    import system rather than something anyone enforced."""
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("cognisom.validation.contract_v1")


def test_nothing_under_cognisom_redefines_the_suite():
    """Forbids the CONSTRUCT -- a class or function definition node by
    one of these names -- not the strings, which this file's own prose
    uses freely. Scanned under cognisom/ only, never tests/."""
    banned = {"ContractV1", "ContractCheck", "ContractResult",
              "run_contract_suite"}
    offenders = []

    for path in (REPO_ROOT / "cognisom").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not any(name in text for name in banned):
            continue                      # cheap pre-filter; AST decides
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)) and node.name in banned:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                                 f"defines {node.name}")

    assert offenders == [], f"{offenders}: {WHY_IT_WENT}"


# ── the old rules, reconstructed, so the fix has teeth ───────────────

@dataclass
class _OldCheck:
    """``ContractCheck``, as it was."""
    name: str
    passed: bool
    message: str = ""
    details: List[str] = field(default_factory=list)


@dataclass
class _OldResult:
    """``ContractResult``, as it was: the word came from all_passed."""
    version: str = "1.0.0"
    backend: str = "cpu"
    checks: List[_OldCheck] = field(default_factory=list)
    run_time: float = 0.0

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def passed_count(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    def summary(self) -> str:
        total = len(self.checks)
        status = "PASSED" if self.all_passed else "FAILED"
        lines = [f"Contract v{self.version} [{self.backend}]: {status} "
                 f"({self.passed_count}/{total} checks, {self.run_time:.2f}s)"]
        for c in self.checks:
            lines.append(f"  [{'+' if c.passed else 'X'}] {c.name}: {c.message}")
        return "\n".join(lines)


# The five no-data early returns, messages verbatim from the deleted
# file. Measured on 2026-12-02 by calling each one with nothing to work
# on: all five returned passed=True.
_OLD_EARLY_RETURNS = {
    "field_schema": "No fields to validate (acceptable for cell-only runs)",
    "coupling_rules": "No event log available (ordering assumed correct)",
    "mass_conservation": "No cells for conservation check",
    "deterministic_replay": "No engine provided; replay test skipped",
    "gpu_cpu_parity": "Parity check skipped (both backends needed)",
}

# Of those, the three the runner reached on the docstring's own usage --
# one valid cell, no engine, no fields -- so mass_conservation had a cell
# to look at and the parity check was never called.
_VACUOUS_ON_THE_DOCUMENTED_USAGE = [
    "field_schema", "coupling_rules", "deterministic_replay",
]

# What run_contract_suite called, in order (contract_v1.py:549-553).
# check_gpu_cpu_parity is defined at :427 and absent from this list.
_OLD_RUNNER_CALLS = ["cell_state_schema", "field_schema", "coupling_rules",
                     "mass_conservation", "deterministic_replay"]
_OLD_CHECKS_DEFINED = _OLD_RUNNER_CALLS + ["gpu_cpu_parity"]


def test_the_old_summary_printed_passed_for_three_checks_that_measured_nothing():
    """The headline, reproduced: one valid cell in, PASSED (5/5) out."""
    checks = [_OldCheck("cell_state_schema", True, "1 cells validated OK")]
    for name in _OLD_RUNNER_CALLS[1:]:
        if name in _VACUOUS_ON_THE_DOCUMENTED_USAGE:
            checks.append(_OldCheck(name, True, _OLD_EARLY_RETURNS[name]))
        else:
            checks.append(_OldCheck(name, True, "Metabolic consistency OK"))

    headline = _OldResult(checks=checks).summary().split("\n")[0]

    assert headline == "Contract v1.0.0 [cpu]: PASSED (5/5 checks, 0.00s)"
    measured_nothing = [c for c in checks
                        if c.name in _VACUOUS_ON_THE_DOCUMENTED_USAGE]
    assert len(measured_nothing) == 3
    assert all(c.passed for c in measured_nothing), (
        "each of the three contributed a True to all_passed while its own "
        "message said it had no data")


def test_every_one_of_the_five_early_returns_claimed_a_pass():
    """Not one of them was neutral: absence always scored favourably."""
    results = [_OldCheck(name, True, msg)
               for name, msg in _OLD_EARLY_RETURNS.items()]

    assert len(results) == 5
    assert _OldResult(checks=results).all_passed is True
    assert _OldResult(checks=results).passed_count == 5
    assert _OldResult(checks=results).summary().startswith(
        "Contract v1.0.0 [cpu]: PASSED (5/5 checks"), (
        "a suite in which literally every check had no data to work on "
        "still printed PASSED")


def test_the_old_runner_evaluated_five_of_its_six_checks():
    """5/5 was the whole suite's score for five sixths of the suite."""
    assert len(_OLD_CHECKS_DEFINED) == 6
    assert len(_OLD_RUNNER_CALLS) == 5
    assert "gpu_cpu_parity" not in _OLD_RUNNER_CALLS
    assert "5/5" in _OldResult(
        checks=[_OldCheck(n, True) for n in _OLD_RUNNER_CALLS]).summary()


def test_the_old_coupling_check_passed_vacuously_on_a_real_event_log():
    """The key mismatch that made real data as toothless as no data.

    The old rule read ``e.get("type", "")``; EngineRunner's log writes
    ``event``. Below, death precedes diffusion inside one timestep --
    a genuine violation of 'diffusion_before_uptake ... immune_before
    _death' -- and the old rule found none.
    """
    EXPECTED_ORDER = ["diffusion", "uptake", "metabolism", "phase",
                      "division", "immune", "death"]

    def old_rule(event_log, stage_key):
        violations = []
        step_events: dict = {}
        for e in event_log:
            step_events.setdefault(e.get("time", 0.0), []).append(
                e.get(stage_key, ""))
        for t, events in step_events.items():
            last_idx = -1
            for ev in events:
                for i, expected in enumerate(EXPECTED_ORDER):
                    if expected in ev.lower():
                        if i < last_idx:
                            violations.append(f"t={t}: '{ev}' out of order")
                        last_idx = max(last_idx, i)
        return violations

    # EngineRunner's real shape: dashboard/engine_runner.py:1023
    real_log = [
        {"time": 1.0, "step": 1, "event": "cell_death", "data": {}},
        {"time": 1.0, "step": 1, "event": "diffusion_step", "data": {}},
    ]

    assert old_rule(real_log, "type") == [], (
        "the key the check read is absent from the log it would have been "
        "given, so every event read as '' and nothing was compared")
    assert len(old_rule(real_log, "event")) == 1, (
        "reading the key the log actually writes finds the violation, which "
        "is how we know the pass was the mismatch and not the ordering")


def test_the_old_cell_accessor_raised_on_the_only_real_cell_container():
    """``_get_engine_cells`` could not read CellularModule.cells.

    It did ``[c if isinstance(c, dict) else vars(c) for c in cell_list]``.
    ``cells`` is ``Dict[int, CellState]`` (cellular_module.py:435), so
    iteration yields int keys and ``vars(0)`` raises. Repair was not a
    matter of passing the engine in.
    """
    from cognisom.modules.cellular_module import CellState

    def old_accessor(cell_list):
        return [c if isinstance(c, dict) else vars(c) for c in cell_list]

    a_cell = CellState.__new__(CellState)
    assert isinstance(vars(a_cell), dict), "a CellState itself is readable"

    with pytest.raises(TypeError):
        old_accessor({0: a_cell, 1: CellState.__new__(CellState)})


def test_the_old_coupling_check_raised_on_the_event_bus_log():
    """The other real event log holds tuples, not dicts."""
    from cognisom.core.event_bus import EventBus

    bus = EventBus()
    bus.emit("cell_divided", {"cell_id": 1})
    bus.process_events()

    assert bus.event_log and isinstance(bus.event_log[0], tuple), (
        "core/event_bus.py:283 appends (event_type, data)")
    with pytest.raises(AttributeError):
        [e.get("time", 0.0) for e in bus.event_log]


# ── the deletion moved nothing else ──────────────────────────────────

def test_the_validation_package_still_exposes_exactly_what_it_did():
    """Measured before the deletion: 12 names in __all__, all resolving
    through the lazy __getattr__. contract_v1 was never among them, which
    is part of why nothing imported it."""
    import cognisom.validation as V

    assert len(V.__all__) == 12
    assert "ContractV1" not in V.__all__
    assert "run_contract_suite" not in V.__all__
    for name in V.__all__:
        assert getattr(V, name) is not None, f"{name} no longer resolves"


def test_a_real_validation_entry_point_still_imports():
    """A genuine result must score exactly as before: the sibling module
    the suite sat next to is untouched by the deletion."""
    from cognisom.validation.benchmarks import get_all_benchmarks

    assert len(get_all_benchmarks()) > 0
