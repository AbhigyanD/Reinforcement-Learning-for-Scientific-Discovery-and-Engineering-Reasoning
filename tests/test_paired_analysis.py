import copy
import json
from pathlib import Path

import pytest

from sciforge import paired_analysis as pa


@pytest.fixture
def run_report():
    path = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-30-recovery-metrics.json"
    return json.loads(path.read_text())


@pytest.fixture
def evaluation(run_report):
    return run_report["arms"]["onpolicy"]["evaluation"]


def test_matched_cases(evaluation):
    assert len(pa.matched_cases(evaluation)) == evaluation["count"]
    broken = copy.deepcopy(evaluation)
    broken["cases"][1] = broken["cases"][0]
    with pytest.raises(ValueError, match="unique"):
        pa.matched_cases(broken)
    broken = copy.deepcopy(evaluation)
    broken["cases"][0]["candidate"]["id"] = 99
    with pytest.raises(ValueError, match="mismatch"):
        pa.matched_cases(broken)
    with pytest.raises(ValueError, match="Complete"):
        pa.matched_cases({"count": 16})


def test_validate_case_metrics(evaluation):
    assert pa.validate_case_metrics(evaluation)
    changed = copy.deepcopy(evaluation)
    row = next(c["frozen"] for c in changed["cases"] if c["frozen"]["valid"])
    row["conductivity_recovered"] = not row["conductivity_recovered"]
    with pytest.raises(ValueError, match="pass flag"):
        pa.validate_case_metrics(changed)
    changed = copy.deepcopy(evaluation)
    row = next(c["frozen"] for c in changed["cases"] if not c["frozen"]["valid"])
    row["conductivity_error"] = 0
    with pytest.raises(ValueError, match="Invalid answer"):
        pa.validate_case_metrics(changed)


def test_audit_summary(evaluation):
    assert pa.audit_summary(evaluation)
    broken = copy.deepcopy(evaluation)
    broken["candidate"]["conductivity_recovery_rate"] = 1
    with pytest.raises(ValueError, match="Summary mismatch"):
        pa.audit_summary(broken)


def test_ablation_audit(run_report):
    assert set(pa.audit_ablation(run_report)) == set(run_report["arms"])
    run_report["arms"]["onpolicy"]["evaluation"]["eval_seed"] += 1
    with pytest.raises(ValueError, match="disagree"):
        pa.audit_ablation(run_report)


def test_paired_contingency():
    cases = [{"frozen": {"success": a}, "candidate": {"success": b}}
             for a, b in [(True, True), (False, False), (False, True), (False, True), (True, False)]]
    assert pa.paired_contingency(cases, "success") == {
        "both_pass": 1, "both_fail": 1, "gained": 2, "lost": 1, "count": 5, "rate_delta": 0.2,
    }
    with pytest.raises(ValueError, match="Unsupported"):
        pa.paired_contingency(cases, "reward")


def test_exact_paired_pvalue():
    assert pa.exact_paired_pvalue(0, 0) == 1
    assert pa.exact_paired_pvalue(5, 0) == pytest.approx(0.0625)
    assert pa.exact_paired_pvalue(0, 5) == pytest.approx(0.0625)
    assert pa.exact_paired_pvalue(1000, 1000) == 1
    with pytest.raises(ValueError):
        pa.exact_paired_pvalue(-1, 1)


def test_bootstrap_mean():
    assert pa.bootstrap_mean([0.5] * 3, draws=10)["interval"] == [0.5, 0.5]
    a = pa.bootstrap_mean([-1, 0, 1], draws=300, seed=8)
    assert a == pa.bootstrap_mean([-1, 0, 1], draws=300, seed=8)
    assert a["mean_delta"] == 0
    assert a["interval"][0] < 0 < a["interval"][1]
    with pytest.raises(ValueError):
        pa.bootstrap_mean([float("nan")])


def test_binary_analysis(evaluation):
    report = pa.binary_analysis(pa.audit_summary(evaluation), "conductivity_recovered", draws=50)
    assert report["rate_delta"] == report["case_bootstrap"]["mean_delta"]
    assert report["count"] == 16
    assert 0 <= report["exact_two_sided_pvalue"] <= 1


def test_error_analysis(evaluation):
    cases = pa.audit_summary(evaluation)
    assert pa.error_analysis(cases, "reward", draws=20)["included_count"] == 16
    outcome = pa.error_analysis(cases, "relative_conductivity_error", draws=20)
    assert outcome["included_count"] == 15
    assert outcome["case_bootstrap"]["mean_delta"] == pytest.approx(
        evaluation["paired_candidate_minus_frozen"]["mean_relative_conductivity_error_delta_jointly_valid"]
    )
    failed = [{"frozen": {"valid": False}, "candidate": {"valid": False}}]
    assert pa.error_analysis(failed, "probe_error")["case_bootstrap"] is None


def test_conductivity_strata(evaluation):
    groups = pa.stratify_conductivity(pa.audit_summary(evaluation))
    assert len(groups) == 4
    assert sum(group["count"] for group in groups) == 16
    assert groups[1]["lower_inclusive"] == 2
    assert groups[1]["upper_exclusive"] == 5
    with pytest.raises(ValueError):
        pa.stratify_conductivity([], (5, 2))


def test_ablation_analysis(run_report):
    result = pa.analyze_ablation(run_report, draws=50)
    assert result["eval_seed"] == 20261230
    assert set(result["arms"]) == set(run_report["arms"])
    assert result["arms"]["onpolicy"]["recovery"]["count"] == 16
    json.dumps(result, allow_nan=False)


def test_audit_fingerprint(evaluation):
    from sciforge.dataset_manifest import dataset_fingerprint

    for case in evaluation["cases"]:
        case["task"] = {"example": case["id"]}
    rows = [{"id": c["id"], "task": c["task"],
             "reference_conductivity": c["frozen"]["reference_conductivity"]}
            for c in evaluation["cases"]]
    evaluation["dataset_sha256"] = dataset_fingerprint(rows)
    assert pa.matched_cases(evaluation)
    evaluation["cases"][0]["task"]["example"] = -1
    with pytest.raises(ValueError, match="fingerprint"):
        pa.matched_cases(evaluation)


def test_replay_verifier():
    import math

    from sciforge.environment import HeatInverseTask, evaluate_proposal
    from sciforge.physics import HeatProblem

    task = HeatInverseTask.from_problem(HeatProblem(9.5, heat_source=2.1))
    score = evaluate_proposal(task, 5.0)
    row = {"id": 0, "reference_conductivity": 9.5, "prediction": 5.0, "terminated": True,
           "valid": True, "success": True, "conductivity_recovered": False,
           "reward": score["reward"], "probe_error": score["error"], "conductivity_error": 4.5,
           "relative_conductivity_error": 4.5/9.5}
    report = {"count": 1, "probe_tolerance": 0.05, "relative_conductivity_tolerance": 0.1,
              "cases": [{"id": 0, "task": task.public_prompt(), "frozen": row.copy(),
                         "candidate": row.copy()}]}
    assert pa.replay_verifier(report)
    changed = report["cases"][0]["candidate"]
    changed["probe_error"] = 0.01
    changed["reward"] = math.exp(-0.01 / 0.5)
    with pytest.raises(ValueError, match="Verifier probe error mismatch"):
        pa.replay_verifier(report)
