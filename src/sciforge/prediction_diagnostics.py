"""Measure whether exported model predictions distinguish individual inverse tasks."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .benchmark import analytical_baseline, task_from_prompt
from .environment import evaluate_proposal
from .paired_analysis import audit_ablation


def score_assignments(cases: list[dict], assignments, probe: float, relative: float) -> dict:
    """Score source predictions against destination tasks; invalids stay in denominator."""
    tasks = [task_from_prompt(pair["task"]) for pair in cases]
    references = [pair["frozen"]["reference_conductivity"] for pair in cases]
    count = valid = success = recovered = 0
    reward = 0.0
    for index, prediction in assignments:
        result = evaluate_proposal(tasks[index], prediction)
        count += 1
        reward += result["reward"]
        if result["valid"]:
            valid += 1
            success += result["error"] <= probe
            recovered += abs(prediction - references[index]) / references[index] <= relative
    if not count:
        raise ValueError("At least one assignment is required")
    return {
        "count": count, "valid_rate": valid / count, "success_rate": success / count,
        "conductivity_recovery_rate": recovered / count, "mean_reward": reward / count,
    }


def rounded_public_task(public: dict) -> dict:
    """Match the six-decimal numeric serialization in scientific_sft.prompt."""
    return {
        k: [float(f"{x:.6f}") for x in v] if isinstance(v, list) else float(f"{v:.6f}")
        for k, v in public.items()
    }


def policy_diagnostic(cases: list[dict], policy: str, probe: float, relative: float) -> dict:
    """Compare actual assignments with all cross-task (off-diagonal) assignments."""
    if len(cases) < 2:
        raise ValueError("Cross-task diagnostics require at least two cases")
    predictions = [pair[policy]["prediction"] for pair in cases]
    counts = Counter(p for p in predictions if p is not None)
    matched = score_assignments(cases, enumerate(predictions), probe, relative)
    mismatched = score_assignments(
        cases,
        ((i, p) for i in range(len(cases)) for j, p in enumerate(predictions) if j != i),
        probe, relative,
    )
    return {
        "distinct_valid_predictions": len(counts),
        "modal_share_of_all_cases": max(counts.values(), default=0) / len(cases),
        "prediction_counts": [{"prediction": p, "count": n} for p, n in sorted(counts.items())],
        "invalid_count": sum(p is None for p in predictions),
        "matched": matched, "cross_task": mismatched,
        "matched_minus_cross_task": {
            key: matched[key] - mismatched[key]
            for key in ("success_rate", "conductivity_recovery_rate", "mean_reward")
        },
    }


def diagnose(report: dict) -> dict:
    """Audit one report and compare policies to input-matched analytical controls."""
    records = audit_ablation(report)
    first_name = next(iter(records))
    cases = records[first_name]
    if not all("task" in c for c in cases):
        raise ValueError("Public task records are required")
    evaluation = report["arms"][first_name]["evaluation"]
    probe = evaluation["probe_tolerance"]
    relative = evaluation["relative_conductivity_tolerance"]
    analytical = score_assignments(
        cases,
        ((i, analytical_baseline(task_from_prompt(rounded_public_task(c["task"]))))
         for i, c in enumerate(cases)),
        probe, relative,
    )
    return {
        "eval_seed": evaluation["eval_seed"], "dataset_sha256": evaluation.get("dataset_sha256"),
        "case_count": len(cases),
        "scope": "development diagnostic; cross-task assignments are dependent, not independent samples",
        "rounded_input_analytical": analytical,
        "frozen": policy_diagnostic(cases, "frozen", probe, relative),
        "arms": {name: policy_diagnostic(rows, "candidate", probe, relative)
                 for name, rows in records.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    output = [{"report": path.name, **diagnose(json.loads(path.read_text()))}
              for path in args.reports]
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
