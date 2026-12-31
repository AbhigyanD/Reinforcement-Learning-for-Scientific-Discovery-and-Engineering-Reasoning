import json
from pathlib import Path

from sciforge.multiseed import audit_budgets, summarize_suite
from sciforge.paired_analysis import audit_ablation


def test_saved_repeated_experiment():
    root = Path(__file__).resolve().parents[1] / "docs/experiments"
    suite = json.loads((root / "2026-12-31-matched-suite.json").read_text())
    suite["reports"] = [json.loads((root / name).read_text()) for name in suite["report_files"]]
    assert len(suite["reports"]) == 3
    for report in suite["reports"]:
        audit_ablation(report)
    assert summarize_suite(suite) == suite["summary"]
    assert audit_budgets(suite) == suite["budget_audit"]
    assert suite["budget_audit"]["all_rollouts_matched"]
    assert suite["budget_audit"]["all_optimizer_steps_matched"]
