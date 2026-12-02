"""Validation that reported agreement without comparing anything.

Four faults, in two files that score simulated values against published
benchmarks. Each is the same shape: a number that is a property of the
code rather than a measurement, presented as a measurement.

1. `SimulationValidationAgent._run_benchmark` compared the simulation's
   values to the benchmark's points, breaking out of the loop as soon as
   the simulation ran out. With an empty or short result the error list
   stayed empty, and `np.mean(errors) if errors else 0.0` then reported a
   mean error of **0.0**, which passed the tolerance. A benchmark that
   compared NO points declared perfect agreement.

2. `ScientificValidator._extract_metric` returned a hardcoded `5.0` for
   `glucose_uptake_ratio`. Its benchmark has two points that are
   different quantities -- (0, 1.0) normal and (1, 5.0) cancer -- so a
   constant scored 400% error on one and 0% on the other and the
   benchmark failed at ~200% against a 40% tolerance. It failed in a way
   that reads as a wrong model rather than an absent measurement.

3. The same function computed `tumor_volume_fold` by dividing by
   `engine.config.modules_enabled.get("n_cancer_cells", 20)`.
   `modules_enabled` is a `Dict[str, bool]` of module on/off flags, so
   that key was never present and the default 20 was returned EVERY
   time. Every fold change was measured against a constant 20 whatever
   the run actually seeded.

4. Its fallback returned `0.0` for a metric it could not find. Against a
   zero expectation the scorer's `exp_v == 0` branch gives
   `abs(0.0) * 100 == 0%` error, so a MISSPELLED metric name scored a
   perfect match and strengthened the suite.

Nothing here runs the engine: a benchmark is scored against a stub.
"""
from __future__ import annotations

import numpy as np
import pytest


# ── 1. a benchmark that compared nothing ─────────────────────────────

def _old_rule(errors, tolerance_pct):
    """The scoring this file removed, reconstructed."""
    mean = np.mean(errors) if errors else 0.0
    return mean, mean <= tolerance_pct


def test_the_old_rule_passed_a_benchmark_with_no_comparable_points():
    mean, passed = _old_rule([], tolerance_pct=10.0)

    assert mean == 0.0
    assert passed is True, "this is the defect being fixed"


def test_an_empty_comparison_now_fails_and_says_why():
    from cognisom.agents.simulation_validation_agent import (
        SimulationValidationAgent,
    )

    class _Benchmark:
        name = "Stub"
        description = ""
        category = "stub"
        source = "stub"
        tolerance_pct = 10.0
        module = "cellular"
        metric = "n_cancer"
        data_points = [(0, 1.0), (1, 2.0), (2, 3.0)]

    agent = SimulationValidationAgent.__new__(SimulationValidationAgent)
    # The simulation produces nothing comparable.
    agent._run_simulation = lambda benchmark: []

    result = agent._run_benchmark(_Benchmark())

    assert result.passed is False
    assert result.matched_points == 0
    assert "NOT RUN" in result.details
    assert "no point could be compared" in result.details


def test_a_real_comparison_still_scores_normally():
    from cognisom.agents.simulation_validation_agent import (
        SimulationValidationAgent,
    )

    class _Benchmark:
        name = "Stub"
        description = ""
        category = "stub"
        source = "stub"
        tolerance_pct = 10.0
        module = "cellular"
        metric = "n_cancer"
        data_points = [(0, 10.0), (1, 20.0)]

    agent = SimulationValidationAgent.__new__(SimulationValidationAgent)
    agent._run_simulation = lambda benchmark: [10.0, 20.0]

    result = agent._run_benchmark(_Benchmark())

    assert result.passed is True
    assert result.matched_points == 2
    assert result.actual_error_pct == pytest.approx(0.0)
    assert "NOT RUN" not in result.details


# ── 2-4. metrics that were not measurements ──────────────────────────

class _Engine:
    """Just enough engine for _extract_metric."""

    def __init__(self, state, module_config=None):
        class _Module:
            pass
        mod = _Module()
        mod.config = module_config or {}
        self.modules = {"cellular": mod}
        # _extract_metric reads engine.get_state(), keyed by module name.
        self.get_state = lambda: {"cellular": state}

        class _Config:
            modules_enabled = {"cellular": True}
        self.config = _Config()


def _extract(engine, metric):
    from cognisom.validation.validator import ValidationRunner

    runner = ValidationRunner.__new__(ValidationRunner)
    return runner._extract_metric(engine, "cellular", metric)


def test_an_unmeasured_metric_raises_instead_of_returning_a_constant():
    engine = _Engine({"n_cancer": 40})

    with pytest.raises(NotImplementedError, match="not derived from the engine"):
        _extract(engine, "glucose_uptake_ratio")


def test_a_fold_change_needs_a_real_denominator():
    """The module reports no seeded count, so the fold is unmeasurable --
    it used to come back as n/20 regardless."""
    engine = _Engine({"n_cancer": 40}, module_config={})

    with pytest.raises(ValueError, match="guessed denominator"):
        _extract(engine, "tumor_volume_fold")


def test_a_fold_change_uses_the_count_the_run_actually_seeded():
    engine = _Engine({"n_cancer": 40}, module_config={"n_cancer_cells": 10})

    assert _extract(engine, "tumor_volume_fold") == pytest.approx(4.0)


def test_the_old_denominator_was_always_twenty():
    """modules_enabled is a dict of booleans, so the key never hit and the
    default was returned every time. Pinned so the bug cannot return."""
    from cognisom.core.simulation_engine import SimulationConfig

    enabled = SimulationConfig().modules_enabled

    assert "n_cancer_cells" not in enabled
    assert all(isinstance(v, bool) for v in enabled.values())
    assert enabled.get("n_cancer_cells", 20) == 20


def test_an_unknown_metric_raises_rather_than_scoring_zero():
    engine = _Engine({"n_cancer": 40})

    with pytest.raises(KeyError, match="is not produced by module"):
        _extract(engine, "metric_that_does_not_exist")


def test_why_scoring_zero_was_dangerous():
    """The scorer's zero-expectation branch, reconstructed: a metric that
    returned 0.0 scored a PERFECT match against an expected 0."""
    def error_pct(sim_v, exp_v):
        if exp_v == 0:
            return abs(sim_v) * 100
        return abs(sim_v - exp_v) / abs(exp_v) * 100

    assert error_pct(0.0, 0) == 0.0


def test_a_metric_the_module_does_report_still_works():
    engine = _Engine({"n_cancer": 7})

    assert _extract(engine, "n_cancer_cells") == pytest.approx(7.0)
