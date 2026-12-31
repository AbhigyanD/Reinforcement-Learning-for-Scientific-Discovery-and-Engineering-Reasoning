import pytest

from sciforge import multiseed as ms


def test_seed_plan():
    assert ms.seed_plan(40, 2, 80) == [
        {"sft_seed": 40, "rl_seed": 42, "eval_seed": 80},
        {"sft_seed": 43, "rl_seed": 45, "eval_seed": 80},
    ]
    with pytest.raises(ValueError, match="overlaps"):
        ms.seed_plan(40, 2, 44)
    with pytest.raises(ValueError):
        ms.seed_plan(-1, 2, 80)


def test_suite_smoke():
    pytest.importorskip("torch")
    result = ms.run_suite(start_seed=70, repetitions=2, eval_seed=88,
                          sft_count=2, validation_count=1, sft_steps=1,
                          rl_steps=1, group_size=2, eval_count=2, include_cases=True)
    assert len(result["reports"]) == 2
    first, second = result["reports"]
    assert first["seeds"]["sft_train"] != second["seeds"]["sft_train"]
    a = first["arms"]["onpolicy"]["evaluation"]
    b = second["arms"]["onpolicy"]["evaluation"]
    assert a["dataset_sha256"] == b["dataset_sha256"]


def test_replicate_summary_no_pseudoreplication():
    reports = []
    for i, delta in enumerate((0.1, -0.1)):
        reports.append({
            "seeds": {"sft_train": 3*i, "sft_validation": 3*i+1, "rl_train": 3*i+2},
            "configuration": {"eval_count": 10},
            "arms": {"test": {"evaluation": {
                "eval_seed": 99, "dataset_sha256": "hash",
                "frozen": {k: 0.5 for k in ("success_rate", "conductivity_recovery_rate", "mean_reward")},
                "candidate": {k: 0.5+delta for k in ("success_rate", "conductivity_recovery_rate", "mean_reward")},
            }}},
        })
    suite = {"reports": reports, "shared_eval_seed": 99}
    summary = ms.summarize_suite(suite)
    assert summary["replicate_count"] == 2
    metric = summary["arms"]["test"]["conductivity_recovery_rate"]
    assert metric["mean_delta"] == pytest.approx(0)
    assert metric["sample_sd"] == pytest.approx(0.141421356)
    reports[1]["seeds"]["rl_train"] = reports[0]["seeds"]["rl_train"]
    with pytest.raises(ValueError, match="overlap"):
        ms.summarize_suite(suite)


def test_audit_budgets():
    report = {"seeds": {"sft_train": 42}, "arms": {
        "a": {"training": {"rollouts": 32, "optimizer_steps": 4}},
        "b": {"training": {"rollouts": 32, "optimizer_steps": 8}},
    }}
    audit = ms.audit_budgets({"reports": [report]})
    assert audit["all_rollouts_matched"]
    assert not audit["all_optimizer_steps_matched"]


def test_multiseed_cli_requires_eval_seed(monkeypatch):
    monkeypatch.setattr("sys.argv", ["multiseed"])
    with pytest.raises(SystemExit) as error:
        ms.main()
    assert error.value.code == 2


def test_cli_passes_optimizer_cap(monkeypatch, capsys):
    captured = {}

    def fake_suite(**kwargs):
        captured.update(kwargs)
        return {"reports": []}

    monkeypatch.setattr("sys.argv", ["multiseed", "--eval-seed", "88", "--match-optimizer-updates"])
    monkeypatch.setattr(ms, "run_suite", fake_suite)
    monkeypatch.setattr(ms, "summarize_suite", lambda suite: {})
    ms.main()
    assert captured["match_optimizer_updates"] is True
    assert "budget_audit" in capsys.readouterr().out
