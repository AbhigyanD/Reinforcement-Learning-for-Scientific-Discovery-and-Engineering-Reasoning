import pytest

torch = pytest.importorskip("torch")
from sciforge.generate import generate  # noqa: E402
from sciforge.scientific_sft import batch, encode, example, prompt, run  # noqa: E402


def test_prompt_does_not_depend_on_label():
    row = generate(1)[0]
    assert prompt(row) == prompt({**row, "reference_conductivity": 999})


def test_answer_only_mask():
    row = generate(1)[0]
    x, y = example(row)
    n = len(prompt(row))
    assert y[:n - 1] == [-100] * (n - 1)
    assert y[n - 1:] == encode(f'{row["reference_conductivity"]:.4f}\n')
    assert len(x) == len(y)


def test_batch_and_training_smoke():
    x, y = batch(generate(3))
    assert x.shape == y.shape
    assert torch.all((y == -100).any(dim=1))
    result = run(count=2, test_count=2, steps=1)
    assert 0 <= result["mean_reward"] <= 1
    assert 0 <= result["success_rate"] <= result["valid_rate"] <= 1
