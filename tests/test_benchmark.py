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


def test_baseline_parameter_recovery_metrics():
    from sciforge.benchmark import benchmark

    report = benchmark(20, 20261231)
    assert report["relative_conductivity_tolerance"] == 0.1
    assert report["methods"]["analytical"]["conductivity_recovery_rate"] == 1
    assert 0 <= report["methods"]["midpoint"]["conductivity_recovery_rate"] <= 1
    assert report["methods"]["analytical"]["mean_relative_conductivity_error"] < 1e-8
    with pytest.raises(ValueError, match="relative tolerance"):
        benchmark(20, relative_tolerance=float("nan"))
