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

    row = {"terminated": False, "valid": False, "success": False, "reward": 0.0}
    metrics = _summarize([row])
    assert metrics["mean_probe_error_valid"] is None
    assert metrics["mean_conductivity_error_valid"] is None
    assert metrics["valid_rate"] == metrics["success_rate"] == 0


def test_rl_refuses_to_overwrite_frozen_checkpoint(tmp_path):
    pytest.importorskip("torch")
    from sciforge.grpo import run

    path = tmp_path / "policy.pt"
    with pytest.raises(ValueError, match="must not overwrite"):
        run(steps=1, checkpoint=path, output_checkpoint=path)
