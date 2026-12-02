"""The calibrator optimised a flat function and reported an improvement.

`ParameterCalibrator._objective` builds a SimulationEngine, registers the
benchmark's module, calls `engine.initialize()` -- and then, for any
benchmark whose x axis is not time, throws it away:

    else:
        # Non-time axis — use initial values
        sim_values = [0.0] * len(x_points)

It never used the initial values; it used zeros. And the normalisation
below it is `scale = np.maximum(np.abs(exp_arr), 1.0)`, so all-zero
predictions give

    mean(((0 - exp) / |exp|) ** 2) == 1.0   exactly, wherever every |y| >= 1

The objective was therefore the CONSTANT 1.0, whatever the parameters
were. The optimiser minimised a flat function, every parameter it
returned was its starting value, and the "Improvement" on
``?page=validation`` was a property of the benchmark's y values -- whether
any of them happened to fall below 1.0 -- rather than of the fit.

The three paths where the calibrator gives up (scipy absent, no tunable
parameters, non-time axis) also reported `initial_error=0.0,
final_error=0.0, improvement_pct=0.0`. A zero error is the BEST possible
fit, so giving up rendered identically to succeeding perfectly, and only
`converged=False` told them apart.

No engine is run here: the objective is probed directly and the
give-up paths need no optimiser.
"""
from __future__ import annotations

import numpy as np
import pytest

from cognisom.validation.calibrator import (
    CalibrationResult,
    ParameterCalibrator,
)


class _Benchmark:
    """Minimal stand-in for a BenchmarkDataset."""

    def __init__(self, x_units, y_values, module="cellular",
                 metric="n_cancer", name="Stub"):
        self.name = name
        self.module = module
        self.metric = metric
        self.x_units = x_units
        self.x_values = np.arange(len(y_values), dtype=float)
        self.y_values = np.asarray(y_values, dtype=float)
        self.sim_config = {}
        self.tolerance_pct = 20.0


# ── the constant objective, reconstructed ────────────────────────────

def _old_objective(benchmark):
    """What the else-branch computed, for any parameter vector."""
    sim = np.zeros(len(benchmark.x_values))
    exp = benchmark.y_values
    scale = np.maximum(np.abs(exp), 1.0)
    return float(np.mean(((sim - exp) / scale) ** 2))


def test_the_old_objective_was_exactly_one_for_a_non_time_benchmark():
    """Every |y| >= 1, so every term is (exp/|exp|)**2 == 1."""
    benchmark = _Benchmark("type_index", [1.0, 5.0])

    assert _old_objective(benchmark) == pytest.approx(1.0)


def test_it_was_one_regardless_of_the_values():
    for y in ([1.0, 5.0], [10.0, 200.0, 3000.0], [2.5] * 9):
        assert _old_objective(_Benchmark("cells", y)) == pytest.approx(1.0)


def test_the_improvement_came_from_the_data_not_the_fit():
    """The only way the old objective moved off 1.0 was a y value below
    1.0 -- a property of the benchmark, with the parameters untouched."""
    below_one = _old_objective(_Benchmark("type_index", [0.2, 0.4]))

    assert below_one < 1.0
    assert below_one == pytest.approx(np.mean([0.2 ** 2, 0.4 ** 2]))


# ── the objective refuses rather than fabricating ────────────────────

def test_the_objective_refuses_a_non_time_axis():
    calibrator = ParameterCalibrator.__new__(ParameterCalibrator)

    with pytest.raises(ValueError, match="constant 1.0"):
        calibrator._objective(np.array([]), [],
                              _Benchmark("type_index", [1.0, 5.0]))


# ── calibrate() gives up out loud ────────────────────────────────────

def test_a_non_time_benchmark_is_reported_as_not_calibratable():
    calibrator = ParameterCalibrator()
    result = calibrator.calibrate(_Benchmark("type_index", [1.0, 5.0]))

    assert result.not_calibratable is not None
    assert "not time" in result.not_calibratable
    assert result.converged is False


def test_giving_up_reports_no_error_rather_than_a_perfect_one():
    """0.0 is the BEST possible error. Reporting it when nothing was
    fitted made refusal indistinguishable from a flawless fit."""
    calibrator = ParameterCalibrator()
    result = calibrator.calibrate(_Benchmark("type_index", [1.0, 5.0]))

    assert result.initial_error is None
    assert result.final_error is None
    assert result.improvement_pct is None


def test_a_module_with_no_tunable_parameters_says_so():
    calibrator = ParameterCalibrator()
    result = calibrator.calibrate(
        _Benchmark("hours", [1.0, 2.0], module="no_such_module"))

    assert result.not_calibratable is not None
    assert "no_such_module" in result.not_calibratable
    assert result.initial_error is None


def test_the_export_keeps_none_and_names_the_reason():
    result = CalibrationResult(
        benchmark_name="Stub", parameters={}, initial_error=None,
        final_error=None, improvement_pct=None, iterations=0,
        converged=False, elapsed_sec=0.01,
        not_calibratable="x axis is 'type_index', not time")

    exported = result.to_dict()

    assert exported["initial_error"] is None
    assert exported["final_error"] is None
    assert exported["improvement_pct"] is None
    assert "not time" in exported["not_calibratable"]


def test_a_real_result_still_exports_numbers():
    result = CalibrationResult(
        benchmark_name="Stub", parameters={"k": 1.5}, initial_error=0.84,
        final_error=0.21, improvement_pct=75.0, iterations=12,
        converged=True, elapsed_sec=3.2)

    exported = result.to_dict()

    assert exported["initial_error"] == 0.84
    assert exported["final_error"] == 0.21
    assert exported["improvement_pct"] == 75.0
    assert exported["not_calibratable"] is None


# ── the page cannot format None with :.4f ────────────────────────────

def test_the_page_guards_the_not_calibratable_case():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "cognisom" / "dashboard"
            / "_pages" / "11_validation.py").read_text(encoding="utf-8")

    assert "result.not_calibratable" in page, (
        "the page formats initial_error with :.4f, which raises on None")
    assert "Not calibratable" in page
