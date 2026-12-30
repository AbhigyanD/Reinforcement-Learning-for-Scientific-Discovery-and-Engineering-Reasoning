from dataclasses import replace

import numpy as np
import pytest

from sciforge.benchmark import task_from_prompt
from sciforge.environment import HeatInverseTask, evaluate_proposal
from sciforge.generate import generate
from sciforge.physics import HeatProblem
from sciforge.probe_diagnostics import diagnose, passing_interval


def test_probe_pass_does_not_imply_conductivity_recovery():
    reference, guess = 9.5, 5.0
    task = HeatInverseTask.from_problem(HeatProblem(reference, heat_source=2.1))
    score = evaluate_proposal(task, guess)
    low, high = passing_interval(task)
    assert score["error"] == pytest.approx(0.02486842105263, abs=1e-10)
    assert score["reward"] > 0.95
    assert low < guess < reference <= high
    assert abs(guess - reference) / reference > 0.47


def test_interval_matches_numeric_verifier_off_grid():
    for row in generate(12, 20261229):
        task = task_from_prompt(row["task"])
        low, high = passing_interval(task)
        assert low - 1e-9 <= row["reference_conductivity"] <= high + 1e-9
        for k in np.linspace(task.min_conductivity, task.max_conductivity, 23):
            score = evaluate_proposal(task, k)
            assert (low <= k <= high) == (score["error"] <= 0.05)


def test_negative_heat_source_and_infeasible_observation():
    task = HeatInverseTask.from_problem(HeatProblem(4.0, heat_source=-7.0), 0.37)
    low, high = passing_interval(task)
    assert low < 4.0 < high
    for k in (low, high):
        assert evaluate_proposal(task, k)["error"] == pytest.approx(0.05, abs=1e-9)
    assert passing_interval(replace(task, observed_temp=1000.0)) is None


@pytest.mark.parametrize("tolerance", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_tolerance(tolerance):
    task = HeatInverseTask.from_problem(HeatProblem(4.0))
    with pytest.raises(ValueError, match="tolerance"):
        passing_interval(task, tolerance)


def test_diagnostic_is_deterministic_and_counted():
    result = diagnose(20, 20261229)
    assert result == diagnose(20, 20261229)
    guess = result["fixed_guess"]
    assert guess["probe_success_rate"] == guess["probe_success_count"] / 20
    assert guess["passing_count_relative_error_over_10_percent"] <= guess["probe_success_count"]
    assert 0 <= result["passing_interval"]["median_width"] <= 9.5
