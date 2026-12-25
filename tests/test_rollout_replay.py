import pytest

torch = pytest.importorskip("torch")
from sciforge.clipped_objective import clipped_objective
from sciforge.rollout_replay import (
    Completion,
    behavior_log_probs,
    replay_log_probs,
    sample_completion,
)
from sciforge.tiny_transformer import TinyTransformer, TransformerConfig


def policy():
    torch.manual_seed(23)
    return TinyTransformer(TransformerConfig(
        vocab_size=8, context_length=10, n_embd=8, n_heads=2, n_layers=1, dropout=0.2,
    )).eval()


def test_replay_matches_sampling_with_dropout_disabled():
    model = policy()
    samples = [sample_completion(model, [1, 2], max_tokens=5, eos_id=0) for _ in range(5)]
    scores, mask = replay_log_probs(model, samples)
    old = behavior_log_probs(samples, scores)
    torch.testing.assert_close(scores[mask], old[mask], rtol=1e-5, atol=1e-6)
    assert scores.requires_grad and not old.requires_grad
    for sample in samples:
        assert sample.terminated == (sample.token_ids[-1] == 0)


def test_replay_masks_padding_and_aligns_first_generated_token():
    model = policy()
    samples = [
        Completion((1, 2), (3, 0), (-1., -1.), True),
        Completion((1,), (5,), (-1.,), False),
    ]
    scores, mask = replay_log_probs(model, samples)
    assert mask.tolist() == [[True, True], [True, False]]
    logits, _ = model(torch.tensor([[1, 2]]))
    assert scores[0, 0].item() == pytest.approx(logits[0, -1].log_softmax(-1)[3].item())
    assert scores[1, 1].item() == 0


def test_clipped_objective_backpropagates_through_replay():
    model = policy()
    samples = [sample_completion(model, [1, 2], max_tokens=4, eos_id=0) for _ in range(2)]
    scores, mask = replay_log_probs(model, samples)
    old = behavior_log_probs(samples, scores)
    loss, stats = clipped_objective(scores, old, old, torch.tensor([1., -1.]), mask)
    loss.backward()
    assert stats["clip_fraction"].item() == 0
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    updated, updated_mask = replay_log_probs(model, samples)
    assert torch.equal(mask, updated_mask)
    assert not torch.allclose(updated[mask], scores[mask])
    torch.testing.assert_close(behavior_log_probs(samples, updated), old, rtol=0, atol=0)


def test_context_budget_and_mode_are_enforced():
    model = policy()
    sample = sample_completion(model, [1] * 10, max_tokens=3, eos_id=0)
    assert len(sample.token_ids) == 1
    replay_log_probs(model, [sample])
    model.train()
    with pytest.raises(ValueError, match="eval"):
        sample_completion(model, [1], max_tokens=1, eos_id=0)
    with pytest.raises(ValueError, match="eval"):
        replay_log_probs(model, [sample])
