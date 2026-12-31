"""Auditable paired evaluation analysis, independent of model-training dependencies."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np

from .benchmark import task_from_prompt
from .dataset_manifest import dataset_fingerprint
from .environment import evaluate_proposal


def matched_cases(evaluation: dict) -> list[dict]:
    """Require complete, unique same-case pairs before doing paired statistics."""
    cases = evaluation.get("cases")
    if not isinstance(cases, list) or not cases or len(cases) != evaluation["count"]:
        raise ValueError("Complete nonempty case records are required")
    ids = set()
    for case in cases:
        identifier = case["id"]
        if type(identifier) is not int or identifier < 0 or identifier in ids:
            raise ValueError("Case IDs must be unique nonnegative integers")
        ids.add(identifier)
        before, after = case["frozen"], case["candidate"]
        if before["id"] != identifier or after["id"] != identifier:
            raise ValueError("Case ID mismatch")
        reference = before["reference_conductivity"]
        if not math.isfinite(reference) or reference <= 0 or after["reference_conductivity"] != reference:
            raise ValueError("Mismatched or invalid reference conductivity")
    if "dataset_sha256" in evaluation:
        rows = [{"id": c["id"], "task": c["task"],
                 "reference_conductivity": c["frozen"]["reference_conductivity"]} for c in cases]
        if dataset_fingerprint(rows) != evaluation["dataset_sha256"]:
            raise ValueError("Evaluation dataset fingerprint mismatch")
    return cases


def validate_case_metrics(evaluation: dict) -> list[dict]:
    """Cross-check recorded flags and errors; invalid answers cannot count as passes."""
    cases = matched_cases(evaluation)
    probe = evaluation["probe_tolerance"]
    relative = evaluation["relative_conductivity_tolerance"]
    if not all(math.isfinite(x) and x > 0 for x in (probe, relative)):
        raise ValueError("Both error thresholds must be finite and positive")
    for pair in cases:
        for row in (pair["frozen"], pair["candidate"]):
            flags = ("valid", "success", "conductivity_recovered", "terminated")
            if any(type(row[k]) is not bool for k in flags):
                raise ValueError("Case flags must be boolean")
            errors = ("probe_error", "conductivity_error", "relative_conductivity_error")
            if not row["valid"]:
                if (row["success"] or row["conductivity_recovered"] or row["reward"] != 0
                        or any(row[k] is not None for k in (*errors, "prediction"))):
                    raise ValueError("Invalid answer has non-null errors or a passing flag")
                continue
            if not row["terminated"] or any(not math.isfinite(row[k]) or row[k] < 0 for k in errors):
                raise ValueError("Valid answer has invalid error or termination")
            if not math.isfinite(row["prediction"]) or row["prediction"] <= 0:
                raise ValueError("Valid answer has invalid prediction")
            error = abs(row["prediction"] - row["reference_conductivity"])
            if not math.isclose(error, row["conductivity_error"], abs_tol=1e-12):
                raise ValueError("Absolute conductivity error mismatch")
            if not math.isclose(error / row["reference_conductivity"],
                                row["relative_conductivity_error"], abs_tol=1e-12):
                raise ValueError("Relative conductivity error mismatch")
            if (row["success"] != (row["probe_error"] <= probe)
                    or row["conductivity_recovered"] != (row["relative_conductivity_error"] <= relative)):
                raise ValueError("Case pass flag contradicts threshold")
            if not math.isclose(row["reward"], math.exp(-row["probe_error"] / 0.5), abs_tol=1e-12):
                raise ValueError("Reward inconsistent with probe error")
    return cases


def replay_verifier(evaluation: dict) -> list[dict]:
    """Re-score exported predictions independently when public task context is present."""
    cases = validate_case_metrics(evaluation)
    if not all("task" in pair for pair in cases):
        raise ValueError("Public task context is required for verifier replay")
    for pair in cases:
        task = task_from_prompt(pair["task"])
        for row in (pair["frozen"], pair["candidate"]):
            score = evaluate_proposal(task, row["prediction"])
            if score["valid"] != row["valid"]:
                raise ValueError("Verifier validity mismatch")
            if row["valid"] and not math.isclose(score["error"], row["probe_error"], abs_tol=1e-9):
                raise ValueError("Verifier probe error mismatch")
    return cases


def audit_summary(evaluation: dict) -> list[dict]:
    """Recompute all reported per-policy summary values from matched cases."""
    cases = (replay_verifier(evaluation) if "dataset_sha256" in evaluation
             else validate_case_metrics(evaluation))
    for policy in ("frozen", "candidate"):
        rows = [case[policy] for case in cases]
        valid = [row for row in rows if row["valid"]]
        expected = {"valid_count": len(valid), "mean_reward": mean(r["reward"] for r in rows)}
        for metric, column in (("terminated_rate", "terminated"), ("valid_rate", "valid"),
                               ("success_rate", "success"),
                               ("conductivity_recovery_rate", "conductivity_recovered")):
            expected[metric] = mean(row[column] for row in rows)
        for column in ("probe_error", "conductivity_error", "relative_conductivity_error"):
            expected[f"mean_{column}_valid"] = mean(r[column] for r in valid) if valid else None
        for key, value in expected.items():
            actual = evaluation[policy][key]
            if value is None and actual is None:
                continue
            if value is None or actual is None or not math.isclose(value, actual, abs_tol=1e-12):
                raise ValueError(f"Summary mismatch: {policy}.{key}")
    return cases


def audit_ablation(report: dict) -> dict[str, list[dict]]:
    """Ensure every continuation uses the identical frozen baseline and task sequence."""
    if not report.get("arms"):
        raise ValueError("No ablation arms")
    records = {}
    signature = None
    for name, arm in report["arms"].items():
        evaluation = arm["evaluation"]
        cases = audit_summary(evaluation)
        current = (evaluation["eval_seed"], evaluation.get("dataset_sha256"),
                   evaluation["count"], evaluation["decode"],
                   evaluation["probe_tolerance"], evaluation["relative_conductivity_tolerance"],
                   [pair["frozen"] for pair in cases])
        if signature is not None and current != signature:
            raise ValueError("Ablation arms disagree on evaluation or frozen policy")
        signature = current
        records[name] = cases
    return records


def paired_contingency(cases: list[dict], flag: str) -> dict:
    """Count concordant and discordant paired binary outcomes."""
    if flag not in ("success", "conductivity_recovered", "valid", "terminated"):
        raise ValueError("Unsupported binary metric")
    if not cases:
        raise ValueError("No cases")
    result = {"both_pass": 0, "both_fail": 0, "gained": 0, "lost": 0}
    for case in cases:
        a, b = case["frozen"][flag], case["candidate"][flag]
        key = "both_pass" if a and b else "both_fail" if not a and not b else "gained" if b else "lost"
        result[key] += 1
    return {**result, "count": len(cases), "rate_delta": (result["gained"] - result["lost"]) / len(cases)}


def exact_paired_pvalue(gained: int, lost: int) -> float:
    """Two-sided exact McNemar test under equal discordant outcome probability."""
    if min(gained, lost) < 0 or type(gained) is not int or type(lost) is not int:
        raise ValueError("Discordant counts must be nonnegative integers")
    n = gained + lost
    if not n:
        return 1.0
    # Integer binomial coefficients avoid overflow in intermediate float powers.
    numerator = 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, numerator / (1 << n))


def bootstrap_mean(values, *, draws: int = 2000, seed: int = 2027, confidence: float = 0.95) -> dict:
    """Percentile CI for a paired mean delta; resample the paired differences."""
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected nonempty finite one-dimensional paired differences")
    if draws < 1 or seed < 0 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    # Bound the temporary allocation regardless of the number of draws.
    batch = max(1, min(256, 1_000_000 // len(data)))
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        sampled = rng.integers(0, len(data), size=(count, len(data)))
        estimates[start:start + count] = data[sampled].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(estimates, [tail, 1 - tail])
    return {"mean_delta": float(data.mean()), "interval": [float(low), float(high)],
            "count": len(data), "draws": draws, "seed": seed, "confidence": confidence}


def binary_analysis(cases: list[dict], flag: str, **bootstrap_settings) -> dict:
    """Report paired counts, exact test and case-resampling uncertainty."""
    table = paired_contingency(cases, flag)
    deltas = [int(c["candidate"][flag]) - int(c["frozen"][flag]) for c in cases]
    return {**table, "exact_two_sided_pvalue": exact_paired_pvalue(table["gained"], table["lost"]),
            "case_bootstrap": bootstrap_mean(deltas, **bootstrap_settings)}


def error_analysis(cases: list[dict], field: str, **bootstrap_settings) -> dict:
    """Use only jointly valid rows for conditional error changes; reward uses all rows."""
    if field not in ("reward", "probe_error", "conductivity_error", "relative_conductivity_error"):
        raise ValueError("Unsupported continuous metric")
    selected = cases if field == "reward" else [
        c for c in cases if c["frozen"]["valid"] and c["candidate"]["valid"]
    ]
    values = [c["candidate"][field] - c["frozen"][field] for c in selected]
    return {"total_count": len(cases), "included_count": len(values),
            "case_bootstrap": bootstrap_mean(values, **bootstrap_settings) if values else None}


def stratify_conductivity(cases: list[dict], cutoffs=(2.0, 5.0, 8.0)) -> list[dict]:
    """Stratify recovery counts by reference conductivity without pooling sparse bins."""
    if any(not math.isfinite(x) or x <= 0 for x in cutoffs) or any(
        a >= b for a, b in pairwise(cutoffs)
    ):
        raise ValueError("Cutoffs must be finite positive and increasing")
    bins = [[] for _ in range(len(cutoffs) + 1)]
    for case in cases:
        reference = case["frozen"]["reference_conductivity"]
        index = sum(reference >= boundary for boundary in cutoffs)
        bins[index].append(case)
    bounds = [None, *cutoffs, None]
    return [{"lower_inclusive": bounds[i], "upper_exclusive": bounds[i + 1],
             "count": len(group),
             "probe": paired_contingency(group, "success") if group else None,
             "recovery": paired_contingency(group, "conductivity_recovered") if group else None}
            for i, group in enumerate(bins)]


def analyze_ablation(report: dict, *, draws: int = 2000, seed: int = 2027) -> dict:
    """Analyze one run; uncertainty is conditional on that one trained policy pair."""
    cases = audit_ablation(report)
    settings = {"draws": draws, "seed": seed}
    return {
        "eval_seed": report["seeds"]["held_out"],
        "scope": "case-level uncertainty conditional on a single training run",
        "arms": {
            name: {
                "probe": binary_analysis(rows, "success", **settings),
                "recovery": binary_analysis(rows, "conductivity_recovered", **settings),
                "reward": error_analysis(rows, "reward", **settings),
                "relative_error": error_analysis(rows, "relative_conductivity_error", **settings),
                "conductivity_strata": stratify_conductivity(rows),
            }
            for name, rows in cases.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    print(json.dumps(analyze_ablation(report, draws=args.draws, seed=args.seed),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
