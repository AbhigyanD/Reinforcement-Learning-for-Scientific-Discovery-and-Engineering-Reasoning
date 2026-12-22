import pytest

torch = pytest.importorskip("torch")
from sciforge.clipped_objective import clipped_objective


def test_identity_and_frozen_gradients():
    current = torch.zeros((2, 2), requires_grad=True)
    old = torch.zeros_like(current, requires_grad=True)
    ref = torch.zeros_like(current, requires_grad=True)
    adv = torch.tensor([1., -1.], requires_grad=True)
    loss, stats = clipped_objective(current, old, ref, adv, torch.ones_like(current).bool())
    assert loss.item() == pytest.approx(0)
    assert stats["sampled_kl"].item() == pytest.approx(0)
    loss.backward()
    assert current.grad[0, 0] == pytest.approx(-0.25)
    assert old.grad is None and ref.grad is None and adv.grad is None


def test_clipping_both_advantage_signs():
    current = torch.tensor([[0.7], [-0.7]])
    current.requires_grad_()
    zeros = torch.zeros_like(current)
    loss, stats = clipped_objective(
        current, zeros, zeros, torch.tensor([1., -1.]), torch.ones_like(current).bool(),
        beta=0,
    )
    assert loss.item() == pytest.approx(-0.2)
    assert stats["clip_fraction"].item() == pytest.approx(1)
    loss.backward()
    assert torch.count_nonzero(current.grad) == 0


def test_padding_and_sequence_weighting():
    current = torch.tensor([[0., float("nan")], [0., 0.]], requires_grad=True)
    zeros = torch.zeros_like(current)
    mask = torch.tensor([[True, False], [True, True]])
    loss, _ = clipped_objective(current, zeros, zeros, torch.tensor([1., 1.]), mask)
    assert loss.item() == pytest.approx(-1)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[-0.5, 0.], [-0.25, -0.25]]))


def test_empty_rollout_rejected():
    x = torch.zeros((1, 2))
    with pytest.raises(ValueError):
        clipped_objective(x, x, x, torch.ones(1), x.bool())
