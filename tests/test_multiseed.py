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
