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
