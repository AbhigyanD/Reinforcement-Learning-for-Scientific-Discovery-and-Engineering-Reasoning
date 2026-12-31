"""Repeated-training experimental protocol with one shared untouched evaluation split."""
import argparse
import json
from statistics import mean, stdev


def seed_plan(start_seed: int, repetitions: int, eval_seed: int) -> list[dict]:
    """Allocate disjoint train, validation and continuation seeds across replicates."""
    if min(start_seed, eval_seed) < 0 or repetitions < 1:
        raise ValueError("Expected nonnegative seeds and positive repetitions")
    plans = [{"sft_seed": start_seed + i * 3, "rl_seed": start_seed + i * 3 + 2,
              "eval_seed": eval_seed} for i in range(repetitions)]
    train_seeds = set(range(start_seed, start_seed + 3 * repetitions))
    if eval_seed in train_seeds:
        raise ValueError("Evaluation seed overlaps a train or validation seed")
    return plans


def run_suite(*, start_seed: int, repetitions: int, eval_seed: int, **configuration) -> dict:
    """Run independent training replicates using the same held-out task split."""
    from .grpo_experiment import run_experiment

    plans = seed_plan(start_seed, repetitions, eval_seed)
    reports = [run_experiment(**plan, **configuration) for plan in plans]
    return {"suite_version": 1, "seed_plan": plans, "reports": reports,
            "shared_eval_seed": eval_seed}


def summarize_suite(suite: dict) -> dict:
    """Treat training replicates, not pooled case rows, as units of variation."""
    reports = suite["reports"]
    if not reports:
        raise ValueError("No replicate reports")
    names = set(reports[0]["arms"])
    if not names:
        raise ValueError("No experiment arms")
    config = reports[0]["configuration"]
    fingerprint = reports[0]["arms"][min(names)]["evaluation"]["dataset_sha256"]
    seen = set()
    for report in reports:
        seeds = tuple(report["seeds"][k] for k in ("sft_train", "sft_validation", "rl_train"))
        if len(set(seeds)) != 3 or seen.intersection(seeds) or suite["shared_eval_seed"] in seeds:
            raise ValueError("Replicate training seed overlap")
        seen.update(seeds)
        if set(report["arms"]) != names or report["configuration"] != config:
            raise ValueError("Replicate configuration mismatch")
        for arm in report["arms"].values():
            evaluation = arm["evaluation"]
            if (evaluation["eval_seed"] != suite["shared_eval_seed"]
                    or evaluation["dataset_sha256"] != fingerprint):
                raise ValueError("Replicates must share evaluation cases")
    output = {}
    for arm in sorted(names):
        output[arm] = {}
        for metric in ("success_rate", "conductivity_recovery_rate", "mean_reward"):
            values = [report["arms"][arm]["evaluation"]["candidate"][metric]
                      - report["arms"][arm]["evaluation"]["frozen"][metric] for report in reports]
            output[arm][metric] = {"replicate_deltas": values, "mean_delta": mean(values),
                                   "sample_sd": stdev(values) if len(values) > 1 else None,
                                   "min_delta": min(values), "max_delta": max(values)}
    return {"replicate_count": len(reports), "dataset_sha256": fingerprint,
            "variation_unit": "training replicate conditional on shared evaluation split",
            "arms": output}


def audit_budgets(suite: dict) -> dict:
    """Expose rollout and optimizer comparability for every independent replicate."""
    result = []
    for report in suite["reports"]:
        arms = {name: {key: arm["training"][key] for key in ("rollouts", "optimizer_steps")}
                for name, arm in report["arms"].items()}
        if not arms:
            raise ValueError("No training budgets")
        result.append({"sft_seed": report["seeds"]["sft_train"], "arms": arms,
                       "rollouts_matched": len({a["rollouts"] for a in arms.values()}) == 1,
                       "optimizer_steps_matched": len({a["optimizer_steps"] for a in arms.values()}) == 1})
    return {"replicates": result,
            "all_rollouts_matched": bool(result) and all(r["rollouts_matched"] for r in result),
            "all_optimizer_steps_matched": bool(result) and all(r["optimizer_steps_matched"] for r in result)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("start_seed", 100), ("repetitions", 3), ("sft_count", 32),
                          ("validation_count", 8), ("sft_steps", 40), ("rl_steps", 4),
                          ("group_size", 4), ("eval_count", 16)):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--eval-seed", required=True, type=int)
    parser.add_argument("--include-cases", action="store_true")
    parser.add_argument("--match-optimizer-updates", action="store_true")
    suite = run_suite(**vars(parser.parse_args()))
    suite["summary"] = summarize_suite(suite)
    suite["budget_audit"] = audit_budgets(suite)
    print(json.dumps(suite, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
