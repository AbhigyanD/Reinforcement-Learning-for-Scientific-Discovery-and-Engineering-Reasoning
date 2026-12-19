import pytest

torch = pytest.importorskip("torch")
from sciforge.grpo import advantages, group_loss, run


def test_constant_group_has_zero_advantages():
    torch.testing.assert_close(advantages(torch.ones(4)), torch.zeros(4))


def test_relative_advantages_are_centered():
    a = advantages(torch.tensor([0., 1., 2.]))
    assert a.mean().item() == pytest.approx(0)
    assert a[0] < 0 < a[2]


def test_gradient_favors_high_reward():
    logs = torch.tensor([-1., -1.], requires_grad=True)
    rewards = torch.tensor([0., 1.], requires_grad=True)
    group_loss(logs, rewards).backward()
    assert logs.grad[0] > 0 > logs.grad[1]
    assert rewards.grad is None


def test_group_training_smoke():
    history = run(steps=1, group_size=2, seed=42)
    assert len(history) == 1
    assert 0 <= history[0]['mean_reward'] <= 1
    assert 0 <= history[0]['nonzero_rewards'] <= 2
    assert torch.isfinite(torch.tensor(history[0]['loss']))
