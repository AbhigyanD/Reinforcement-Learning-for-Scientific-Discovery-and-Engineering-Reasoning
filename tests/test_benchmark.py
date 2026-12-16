import pytest

from sciforge.benchmark import analytical_baseline, benchmark, task_from_prompt
from sciforge.environment import evaluate_proposal
from sciforge.generate import generate


@pytest.mark.parametrize("seed", [7, 42, 2026])
def test_analytical_baseline_recovers_reference(seed):
    for row in generate(5, seed):
        task = task_from_prompt(row["task"])
        k = analytical_baseline(task)
        assert k == pytest.approx(row["reference_conductivity"], abs=1e-8)
        assert evaluate_proposal(task, k)["reward"] == pytest.approx(1, abs=1e-8)


def test_benchmark_reproducible():
    result = benchmark(8, 17)
    assert result == benchmark(8, 17)
    assert result["methods"]["analytical"]["success_rate"] == 1.0
    assert result["methods"]["analytical"]["mean_reward"] >= result["methods"]["random"]["mean_reward"]


@pytest.mark.parametrize("tolerance", [0, -1, float("nan")])
def test_invalid_tolerance(tolerance):
    with pytest.raises(ValueError):
        benchmark(2, tolerance=tolerance)
