"""Deterministic non-LLM baselines for the heat inverse benchmark."""
import argparse
import json
import math

import numpy as np

from .environment import HeatInverseTask, evaluate_proposal
from .generate import generate


def task_from_prompt(prompt: dict) -> HeatInverseTask:
    """Reconstruct the public task without access to the reference label."""
    low, high = prompt["allowed_conductivity"]
    return HeatInverseTask(
        length=prompt["length"], heat_source=prompt["heat_source"],
        left_temp=prompt["left_temp"], right_temp=prompt["right_temp"],
        probe_fraction=prompt["probe_fraction"], observed_temp=prompt["observed_temp"],
        min_conductivity=low, max_conductivity=high,
    )


def analytical_baseline(task: HeatInverseTask) -> float:
    """Invert the analytical solution, correcting for the default 31-node interpolation."""
    x = np.linspace(0, task.length, 31)
    probe = task.probe_fraction * task.length
    linear = task.left_temp + (task.right_temp - task.left_temp) * probe / task.length
    coefficient = float(np.interp(probe, x, task.heat_source * x * (task.length - x) / 2))
    delta = task.observed_temp - linear
    if abs(delta) < 1e-12 or abs(coefficient) < 1e-12:
        return (task.min_conductivity + task.max_conductivity) / 2
    return float(np.clip(coefficient / delta, task.min_conductivity, task.max_conductivity))


def benchmark(count: int = 100, seed: int = 2026, tolerance: float = 0.05,
              relative_tolerance: float = 0.1) -> dict:
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not math.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError("relative tolerance must be finite and positive")
    rows = generate(count, seed)
    rng = np.random.default_rng(seed + 1)
    results = {}
    for name in ("midpoint", "random", "analytical"):
        scores, errors, label_errors, relative_errors = [], [], [], []
        for row in rows:
            task = task_from_prompt(row["task"])
            if name == "midpoint":
                k = (task.min_conductivity + task.max_conductivity) / 2
            elif name == "random":
                k = float(rng.uniform(task.min_conductivity, task.max_conductivity))
            else:
                k = analytical_baseline(task)
            score = evaluate_proposal(task, k)
            scores.append(score["reward"])
            errors.append(score["error"])
            label_errors.append(abs(k - row["reference_conductivity"]))
            relative_errors.append(label_errors[-1] / row["reference_conductivity"])
        results[name] = {
            "mean_reward": float(np.mean(scores)),
            "mean_probe_error": float(np.mean(errors)),
            "success_rate": float(np.mean(np.asarray(errors) <= tolerance)),
            "mean_conductivity_error": float(np.mean(label_errors)),
            "conductivity_recovery_rate": float(np.mean(np.asarray(relative_errors) <= relative_tolerance)),
            "mean_relative_conductivity_error": float(np.mean(relative_errors)),
        }
    return {"count": count, "seed": seed, "probe_tolerance": tolerance,
            "relative_conductivity_tolerance": relative_tolerance, "methods": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--relative-tolerance", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.count, args.seed, args.tolerance, args.relative_tolerance), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
