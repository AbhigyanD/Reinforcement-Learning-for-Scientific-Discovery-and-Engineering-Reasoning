import json
from pathlib import Path

import pytest

from sciforge.generate import generate
from sciforge.prediction_diagnostics import diagnose, policy_diagnostic, rounded_public_task


def test_cross_task_control_keeps_constant_prediction_and_invalids():
    rows = generate(3, seed=17)
    cases = [{"task": r["task"], "frozen": {
        "reference_conductivity": r["reference_conductivity"], "prediction": 5.0,
    }} for r in rows]
    output = policy_diagnostic(cases, "frozen", 0.05, 0.1)
    assert output["distinct_valid_predictions"] == 1
    assert output["modal_share_of_all_cases"] == 1
    assert output["cross_task"]["count"] == 6
    assert output["matched_minus_cross_task"] == pytest.approx(
        {"success_rate": 0, "conductivity_recovery_rate": 0, "mean_reward": 0}
    )
    cases[0]["frozen"]["prediction"] = None
    output = policy_diagnostic(cases, "frozen", 0.05, 0.1)
    assert output["invalid_count"] == 1
    assert output["modal_share_of_all_cases"] == pytest.approx(2 / 3)
    assert output["matched"]["valid_rate"] == output["cross_task"]["valid_rate"] == 2 / 3
    with pytest.raises(ValueError, match="at least two"):
        policy_diagnostic(cases[:1], "frozen", 0.05, 0.1)


def test_rounding_does_not_mutate_structure():
    public = {"length": 1.123456789, "allowed_conductivity": [0.5, 9.123456789]}
    assert rounded_public_task(public) == {
        "length": 1.123457, "allowed_conductivity": [0.5, 9.123457]
    }
    assert public["length"] == 1.123456789


def test_saved_case_report_replays_actual_rates():
    root = Path(__file__).resolve().parents[1] / "docs/experiments"
    report = json.loads((root / "2026-12-31-replicate-202700.json").read_text())
    output = diagnose(report)
    assert output["case_count"] == 16
    assert output["rounded_input_analytical"]["conductivity_recovery_rate"] == 1
    for name, arm in report["arms"].items():
        observed = output["arms"][name]["matched"]
        assert observed["count"] == 16
        for key in ("success_rate", "conductivity_recovery_rate", "mean_reward", "valid_rate"):
            assert observed[key] == pytest.approx(arm["evaluation"]["candidate"][key])
        assert output["arms"][name]["cross_task"]["count"] == 240
