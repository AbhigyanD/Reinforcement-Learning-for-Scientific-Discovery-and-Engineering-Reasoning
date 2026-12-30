"""Diagnose how strongly probe-temperature success constrains conductivity.

Run on a development seed, not a final model-evaluation split.
"""

import argparse
import json
import math

import numpy as np

from .benchmark import task_from_prompt
from .environment import HeatInverseTask, evaluate_proposal
from .generate import generate


def passing_interval(
    task: HeatInverseTask, tolerance: float = 0.05,
) -> tuple[float, float] | None:
    """Return the allowed k interval passing the default 31-node probe verifier.

    The centered finite-difference solution is quadratic at the nodes.
    Interpolating the conductivity-independent coefficient reproduces the
    verifier in exact arithmetic. Bounds can differ at floating-point edges.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    x = np.linspace(0.0, task.length, 31)
    probe = task.probe_fraction * task.length
    linear = task.left_temp + (task.right_temp - task.left_temp) * task.probe_fraction
    coefficient = float(np.interp(probe, x, task.heat_source * x * (task.length - x) / 2))
    delta = task.observed_temp - linear
    if not math.isfinite(coefficient) or coefficient == 0 or not math.isfinite(delta):
        raise ValueError("Probe coefficient and temperature excess must be finite and identifiable")

    # Work in inverse conductivity, where the acceptance condition is linear.
    endpoints = sorted(((delta - tolerance) / coefficient, (delta + tolerance) / coefficient))
    low = max(1 / task.max_conductivity, endpoints[0])
    high = min(1 / task.min_conductivity, endpoints[1])
    if low > high:
        return None
    return max(task.min_conductivity, 1 / high), min(task.max_conductivity, 1 / low)


def diagnose(count: int = 1000, seed: int = 20261229, tolerance: float = 0.05) -> dict:
    """Evaluate intervals and a fixed, label-independent guess on generated rows."""
    rows = generate(count, seed)
    widths, errors, relative_errors, successes = [], [], [], []
    for row in rows:
        task = task_from_prompt(row["task"])
        interval = passing_interval(task, tolerance)
        if interval is None:
            raise RuntimeError("Generated task has no passing conductivity interval")
        widths.append(interval[1] - interval[0])
        guess = 5.0
        score = evaluate_proposal(task, guess)
        error = abs(guess - row["reference_conductivity"])
        errors.append(error)
        relative_errors.append(error / row["reference_conductivity"])
        successes.append(score["valid"] and score["error"] <= tolerance)

    # Label errors are reporting diagnostics only, never inputs to the guess.
    passing_relative_errors = [e for e, passed in zip(relative_errors, successes) if passed]
    return {
        "count": count,
        "development_seed": seed,
        "input_precision": "full-precision generated prompts (not rounded model text)",
        "probe_tolerance": tolerance,
        "verifier_nodes": 31,
        "passing_interval": {
            "median_width": float(np.median(widths)),
            "p90_width": float(np.quantile(widths, 0.9)),
            "fraction_width_at_least_2": float(np.mean(np.asarray(widths) >= 2)),
        },
        "fixed_guess": {
            "conductivity": 5.0,
            "probe_success_count": sum(successes),
            "probe_success_rate": float(np.mean(successes)),
            "mean_conductivity_error": float(np.mean(errors)),
            "passing_count_relative_error_over_10_percent": sum(
                e > 0.1 for e in passing_relative_errors
            ),
            "median_relative_error_among_passes": (
                float(np.median(passing_relative_errors)) if passing_relative_errors else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.count, args.seed, args.tolerance), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
