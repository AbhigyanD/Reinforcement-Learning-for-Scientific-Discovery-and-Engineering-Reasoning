import json

import pytest

torch = pytest.importorskip("torch")
from sciforge.grpo_experiment import run_experiment, summarize_training, validate_seeds


@pytest.mark.parametrize("seeds", [(42, 42, 9002), (42, 43, 9002), (42, 44, 43), (42, 44, -1)])
def test_seeds_reject_overlap(seeds):
    with pytest.raises(ValueError, match="distinct"):
        validate_seeds(*seeds)


def test_budget_summary_counts_skipped_groups():
    history = [
        {"nonconstant_rewards": True, "valid_rollouts": 2, "terminated_rollouts": 3},
        {"nonconstant_rewards": False, "valid_rollouts": 0, "terminated_rollouts": 1},
    ]
    assert summarize_training(history, 4, 2) == {
        "groups": 2, "rollouts": 8, "nonconstant_reward_groups": 1,
        "skipped_groups": 1, "valid_rollouts": 2, "terminated_rollouts": 4,
        "optimizer_steps": 2,
    }


def test_matched_experiment_smoke():
    report = run_experiment(sft_count=2, validation_count=1, sft_steps=1,
                            rl_steps=1, group_size=2, eval_count=2, include_cases=True)
    json.dumps(report, allow_nan=False)
    assert report["seeds"] == {
        "sft_train": 42, "sft_validation": 43, "rl_train": 44, "held_out": 9002,
    }
    assert set(report["arms"]) == {"onpolicy", "clipped_1epoch", "clipped_2epoch"}
    assert report["schema_version"] == 2
    assert report["matched_actual_rollouts"]
    frozen_metrics = [arm["evaluation"]["frozen"] for arm in report["arms"].values()]
    assert frozen_metrics[0] == frozen_metrics[1] == frozen_metrics[2]
    for name, arm in report["arms"].items():
        assert arm["evaluation"]["eval_seed"] == 9002
        assert arm["evaluation"]["count"] == 2
        assert [case["id"] for case in arm["evaluation"]["cases"]] == [0, 1]
        training = arm["training"]
        assert training["rollouts"] == 2
        multiplier = 2 if name == "clipped_2epoch" else 1
        assert training["optimizer_steps"] == multiplier * training["nonconstant_reward_groups"]
    actual_updates = {arm["training"]["optimizer_steps"] for arm in report["arms"].values()}
    assert report["matched_actual_optimizer_steps"] == (len(actual_updates) == 1)


def test_matched_optimizer_cap_smoke():
    report = run_experiment(sft_count=2, validation_count=1, sft_steps=1,
                            rl_steps=2, group_size=2, eval_count=2, match_optimizer_updates=True)
    cap = report["arms"]["onpolicy"]["training"]["optimizer_steps"]
    assert report["requested_clipped_optimizer_cap"] == cap
    assert report["matched_actual_rollouts"]
    for arm in report["arms"].values():
        assert arm["training"]["optimizer_steps"] <= cap
    json.dumps(report, allow_nan=False)
