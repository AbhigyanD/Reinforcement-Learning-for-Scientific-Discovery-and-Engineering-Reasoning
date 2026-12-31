"""Run a matched-rollout GRPO ablation and emit a machine-readable report."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import clipped_grpo, grpo, scientific_sft
from .compare_policies import compare


def validate_seeds(sft_seed, rl_seed, eval_seed):
    """Keep SFT training/validation, continuation tasks and evaluation distinct."""
    seeds = (sft_seed, sft_seed + 1, rl_seed, eval_seed)
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("SFT, validation, RL and evaluation seeds must be distinct and nonnegative")


def summarize_training(history, group_size, optimizer_steps):
    groups = len(history)
    signal_groups = sum(item["nonconstant_rewards"] for item in history)
    return {
        "groups": groups,
        "rollouts": groups * group_size,
        "nonconstant_reward_groups": signal_groups,
        "skipped_groups": groups - signal_groups,
        "valid_rollouts": sum(item["valid_rollouts"] for item in history),
        "terminated_rollouts": sum(item["terminated_rollouts"] for item in history),
        "optimizer_steps": optimizer_steps,
    }


def run_experiment(*, sft_seed=42, rl_seed=44, eval_seed=9002, sft_count=64,
                   validation_count=16, sft_steps=80, rl_steps=8, group_size=8,
                   eval_count=32, include_cases=False, match_optimizer_updates=False):
    """Compare the frozen SFT model and three continuations on identical cases.

    The on-policy baseline and one-epoch clipped arm are different objectives.
    Comparing the two clipped arms additionally probes rollout reuse. All arms
    get the same task and rollout budgets; optimizer budgets are logged, not
    asserted to match.
    """
    validate_seeds(sft_seed, rl_seed, eval_seed)
    if min(sft_count, validation_count, sft_steps, rl_steps, eval_count) < 1 or group_size < 2:
        raise ValueError("Expected positive counts and steps and at least two rollouts per group")
    with TemporaryDirectory(prefix="sciforge-ablation-") as directory:
        root = Path(directory)
        frozen = root / "sft.pt"
        sft_metrics = scientific_sft.run(
            count=sft_count, test_count=validation_count, steps=sft_steps,
            seed=sft_seed, checkpoint=frozen,
        )
        arms = {}
        optimizer_cap = None
        for name, epochs in (("onpolicy", None), ("clipped_1epoch", 1), ("clipped_2epoch", 2)):
            candidate = root / f"{name}.pt"
            common = {"steps": rl_steps, "group_size": group_size, "seed": rl_seed,
                      "checkpoint": frozen, "output_checkpoint": candidate}
            if epochs is None:
                history = grpo.run(**common)
                optimizer_steps = sum(item["nonconstant_rewards"] for item in history)
                if match_optimizer_updates:
                    optimizer_cap = optimizer_steps
            else:
                result = clipped_grpo.run(**common, epochs=epochs, max_optimizer_steps=optimizer_cap)
                history = result["history"]
                optimizer_steps = result["optimizer_steps"]
            arms[name] = {
                "training": summarize_training(history, group_size, optimizer_steps),
                "evaluation": compare(frozen, candidate, eval_seed=eval_seed, count=eval_count,
                                      include_cases=include_cases),
            }
    budgets = [arm["training"] for arm in arms.values()]
    return {
        "schema_version": 2,
        "torch_version": str(torch.__version__),
        "seeds": {"sft_train": sft_seed, "sft_validation": sft_seed + 1,
                  "rl_train": rl_seed, "held_out": eval_seed},
        "configuration": {"sft_count": sft_count, "validation_count": validation_count,
                          "sft_steps": sft_steps, "rl_steps": rl_steps,
                          "group_size": group_size, "eval_count": eval_count,
                          "include_cases": include_cases,
                          "match_optimizer_updates": match_optimizer_updates},
        "sft_validation": sft_metrics,
        "arms": arms,
        "requested_clipped_optimizer_cap": optimizer_cap,
        "matched_actual_rollouts": len({budget["rollouts"] for budget in budgets}) == 1,
        "matched_actual_optimizer_steps": (
            len({budget["optimizer_steps"] for budget in budgets}) == 1
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("sft_seed", 42), ("rl_seed", 44), ("eval_seed", 9002),
                          ("sft_count", 64), ("validation_count", 16), ("sft_steps", 80),
                          ("rl_steps", 8), ("group_size", 8), ("eval_count", 32)):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--include-cases", action="store_true")
    parser.add_argument("--match-optimizer-updates", action="store_true")
    print(json.dumps(run_experiment(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
