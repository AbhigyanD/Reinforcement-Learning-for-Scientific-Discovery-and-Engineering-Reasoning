import json

import pytest


def test_warm_start_comparison_smoke(tmp_path):
    pytest.importorskip("torch")
    from sciforge.compare_policies import compare
    from sciforge.grpo import run as run_rl
    from sciforge.scientific_sft import run as run_sft

    frozen = tmp_path / "frozen.pt"
    candidate = tmp_path / "candidate.pt"
    run_sft(count=2, test_count=1, steps=1, seed=42, checkpoint=frozen)
    starting_weights = frozen.read_bytes()
    history = run_rl(steps=1, group_size=2, seed=44, checkpoint=frozen, output_checkpoint=candidate)
    assert frozen.read_bytes() == starting_weights
    assert candidate.is_file()
    assert 0 <= history[0]["valid_rollouts"] <= history[0]["terminated_rollouts"] <= 2
    assert history[0]["nonconstant_rewards"] == (history[0]["reward_std"] > 0)

    report = compare(frozen, candidate, eval_seed=99, count=2)
    same = compare(frozen, frozen, eval_seed=99, count=2)
    assert report["count"] == 2
    assert report["decode"] == {"method": "greedy", "max_tokens": 12}
    assert same["frozen"] == same["candidate"] == report["frozen"]
    paired = same["paired_candidate_minus_frozen"]
    assert paired["mean_reward_delta"] == paired["new_successes"] == paired["lost_successes"] == 0
    json.dumps(report, allow_nan=False)


def test_invalid_predictions_are_not_zero_error():
    pytest.importorskip("torch")
    from sciforge.compare_policies import _summarize

    row = {"terminated": False, "valid": False, "success": False, "reward": 0.0,
           "conductivity_recovered": False}
    metrics = _summarize([row])
    assert metrics["mean_probe_error_valid"] is None
    assert metrics["mean_conductivity_error_valid"] is None
    assert metrics["valid_rate"] == metrics["success_rate"] == 0
    assert metrics["conductivity_recovery_rate"] == 0
    assert metrics["mean_relative_conductivity_error_valid"] is None


def test_rl_refuses_to_overwrite_frozen_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from sciforge.grpo import run

    path = tmp_path / "policy.pt"
    with pytest.raises(ValueError, match="must not overwrite"):
        run(steps=1, checkpoint=path, output_checkpoint=path)


def test_distinct_recovery_and_case_pairs(monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from sciforge import compare_policies
    from sciforge.environment import HeatInverseTask
    from sciforge.physics import HeatProblem

    task = HeatInverseTask.from_problem(HeatProblem(9.5, heat_source=2.1))
    rows = [{"id": i, "reference_conductivity": 9.5, "task": task.public_prompt()}
            for i in range(3)]
    frozen = SimpleNamespace(config=1, eval=lambda: None, predictions=[5.0, 9.5, float("nan")])
    candidate = SimpleNamespace(config=1, eval=lambda: None, predictions=[9.5, 5.0, 9.5])
    monkeypatch.setattr(compare_policies, "generate", lambda count, seed: rows)
    monkeypatch.setattr(compare_policies, "load_policy", lambda checkpoint, vocab: checkpoint)
    monkeypatch.setattr(compare_policies, "decode",
                        lambda model, row, budget: (model.predictions[row["id"]], True))

    report = compare_policies.compare(frozen, candidate, eval_seed=123, count=3, include_cases=True)
    assert report["frozen"]["success_rate"] == pytest.approx(2 / 3)
    assert report["frozen"]["conductivity_recovery_rate"] == pytest.approx(1 / 3)
    assert report["candidate"]["conductivity_recovery_rate"] == pytest.approx(2 / 3)
    assert report["frozen"]["valid_count"] == 2
    assert report["relative_conductivity_tolerance"] == 0.1
    paired = report["paired_candidate_minus_frozen"]
    assert paired["new_conductivity_recoveries"] == 2
    assert paired["lost_conductivity_recoveries"] == 1
    assert paired["jointly_valid_count"] == 2
    assert paired["mean_relative_conductivity_error_delta_jointly_valid"] == 0
    assert [case["id"] for case in report["cases"]] == [0, 1, 2]
    assert len(report["dataset_sha256"]) == 64
    assert report["cases"][0]["task"] == task.public_prompt()
    assert report["cases"][0]["frozen"]["success"]
    assert not report["cases"][0]["frozen"]["conductivity_recovered"]
    invalid = report["cases"][2]["frozen"]
    for field in ("prediction", "relative_conductivity_error", "conductivity_error", "probe_error"):
        assert invalid[field] is None
    assert not invalid["conductivity_recovered"]
    json.dumps(report, allow_nan=False)
    assert "cases" not in compare_policies.compare(frozen, candidate, eval_seed=123, count=3)
    with pytest.raises(ValueError, match="relative conductivity tolerance"):
        compare_policies.compare(frozen, candidate, eval_seed=123, relative_tolerance=float("nan"))
