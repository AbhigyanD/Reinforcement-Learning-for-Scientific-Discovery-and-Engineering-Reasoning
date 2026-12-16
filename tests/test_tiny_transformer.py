"""PyTorch tests are skipped without the optional dependency."""
import pytest

torch = pytest.importorskip("torch")
from sciforge.tiny_transformer import TinyTransformer, TransformerConfig  # noqa: E402
from sciforge.train_tiny import train  # noqa: E402


def test_shapes_loss_and_gradient():
    torch.manual_seed(0)
    model = TinyTransformer(TransformerConfig(11, context_length=8,
                                              n_embd=16, n_heads=4, n_layers=1))
    x = torch.randint(0, 11, (2, 8))
    logits, loss = model(x, x)
    assert logits.shape == (2, 8, 11)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.tokens.weight.grad is not None
    assert torch.isfinite(model.tokens.weight.grad).all()


def test_future_tokens_cannot_influence_previous_logits():
    torch.manual_seed(1)
    model = TinyTransformer(TransformerConfig(13, context_length=8,
                                              n_embd=16, n_heads=4, n_layers=2))
    model.eval()
    a = torch.tensor([[1, 2, 3, 4, 5]])
    b = torch.tensor([[1, 2, 3, 9, 10]])
    with torch.no_grad():
        log_a, _ = model(a)
        log_b, _ = model(b)
    torch.testing.assert_close(log_a[:, :3], log_b[:, :3], rtol=0, atol=1e-6)


def test_generate_length_and_restores_training_mode():
    model = TinyTransformer(TransformerConfig(9, context_length=4,
                                              n_embd=16, n_heads=4, n_layers=1))
    x = torch.tensor([[1, 2]])
    model.train()
    out = model.generate(x, new_tokens=5)
    assert out.shape == (1, 7)
    torch.testing.assert_close(out[:, :2], x)
    assert model.training


def test_invalid_config_and_targets():
    with pytest.raises(ValueError):
        TinyTransformer(TransformerConfig(10, n_embd=15, n_heads=4))
    model = TinyTransformer(TransformerConfig(10, context_length=4))
    with pytest.raises(ValueError):
        model(torch.ones((2, 5), dtype=torch.long))
    with pytest.raises(ValueError):
        model(torch.ones((2, 3), dtype=torch.long), torch.ones((2, 2), dtype=torch.long))


def test_toy_training_loss_decreases():
    losses = train(steps=25, seed=5, context_length=8, batch_size=8)
    assert losses[-1] < losses[0]
    assert all(value == value and value > 0 for value in losses)
