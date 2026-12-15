import json

import pytest

from sciforge.environment import HeatInverseTask, evaluate_proposal
from sciforge.generate import generate
from sciforge.physics import HeatProblem


def test_reference_gets_perfect_reward():
    task = HeatInverseTask.from_problem(HeatProblem(3.0))
    score = evaluate_proposal(task, 3.0)
    assert score["valid"] is True
    assert score["reward"] == pytest.approx(1.0, abs=1e-10)
    assert score["error"] == pytest.approx(0.0, abs=1e-10)


def test_bad_guess_scores_lower():
    task = HeatInverseTask.from_problem(HeatProblem(3.0))
    assert evaluate_proposal(task, 3.0)["reward"] > evaluate_proposal(task, 7.0)["reward"]


@pytest.mark.parametrize("invalid", [-1, 0, 100, None, "invalid", float("nan")])
def test_invalid_guess_scores_zero(invalid):
    task = HeatInverseTask.from_problem(HeatProblem(3.0))
    score = evaluate_proposal(task, invalid)
    assert score["reward"] == 0
    assert score["valid"] is False


def test_reproducible_generated_dataset():
    a, b = generate(5, seed=123), generate(5, seed=123)
    assert a == b
    assert len(a) == 5
    assert all(0.5 <= row["reference_conductivity"] <= 10 for row in a)
    json.dumps(a, allow_nan=False)


def test_probe_fraction_checked():
    with pytest.raises(ValueError):
        HeatInverseTask.from_problem(HeatProblem(3.0), probe_fraction=1.5)
