import pytest

torch = pytest.importorskip("torch")
from sciforge.clipped_grpo import frozen_reference, optimize_group, run, score_completion
from sciforge.generate import generate
from sciforge.rollout_replay import Completion, replay_log_probs
from sciforge.scientific_sft import VOCAB, encode
from sciforge.tiny_transformer import TinyTransformer, TransformerConfig


def setup_group():
    torch.manual_seed(3)
    model = TinyTransformer(TransformerConfig(len(VOCAB), context_length=10,
                                              n_embd=8, n_heads=2, n_layers=1)).eval()
    raw = [Completion((1, 2), (3, 0), (0., 0.), True),
           Completion((1, 2), (5, 0), (0., 0.), True)]
    with torch.no_grad():
        scores, _ = replay_log_probs(model, raw)
    samples = [Completion(sample.prompt_ids, sample.token_ids, tuple(values.tolist()), True)
               for sample, values in zip(raw, scores)]
    return model, frozen_reference(model), samples


def test_multi_epoch_keeps_behavior_and_reference_fixed():
    model, reference, samples = setup_group()
    snapshot = [p.detach().clone() for p in reference.parameters()]
    old = [sample.old_log_probs for sample in samples]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    stats = optimize_group(model, reference, optimizer, samples, [1., 0.],
                           epochs=2, epsilon=0.2, beta=0.04)
    assert stats["optimizer_steps"] == 2
    assert stats["initial_max_log_ratio_error"] < 1e-6
    assert stats["epochs"][0]["clip_fraction"] == 0
    assert all(p.grad is None and not p.requires_grad for p in reference.parameters())
    assert all(torch.equal(a, b) for a, b in zip(snapshot, reference.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(snapshot, model.parameters()))
    assert [sample.old_log_probs for sample in samples] == old


def test_constant_rewards_skip_optimizer():
    model, reference, samples = setup_group()
    snapshot = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    stats = optimize_group(model, reference, optimizer, samples, [0., 0.],
                           epochs=2, epsilon=0.2, beta=0.04)
    assert stats["optimizer_steps"] == 0 and not stats["nonconstant_rewards"]
    assert all(torch.equal(a, b) for a, b in zip(snapshot, model.parameters()))


@pytest.mark.parametrize("text,terminated,valid", [
    ("3\n", True, True), ("3", False, False), ("|\n", True, False), ("99\n", True, False),
])
def test_scoring_matches_baseline(text, terminated, valid):
    tokens = tuple(encode(text))
    sample = Completion((1,), tokens, (0.,) * len(tokens), terminated)
    score = score_completion(generate(1, 44)[0], sample)
    assert score["valid"] is valid
    if not valid:
        assert score["reward"] == 0


def test_cli_programmatic_smoke(tmp_path):
    output = tmp_path / "clipped.pt"
    stats = run(steps=1, group_size=2, epochs=2, output_checkpoint=output)
    assert stats["train_seed"] == 44 and stats["rollouts"] == 2
    assert stats["optimizer_steps"] in (0, 2)
    assert output.exists()


def test_optimizer_cap_preserves_rollout_budget(monkeypatch):
    from sciforge import clipped_grpo as cg

    calls = []

    def optimize(model, reference, optimizer, samples, rewards, *, epochs, epsilon, beta):
        calls.append(epochs)
        return {"nonconstant_rewards": True, "optimizer_steps": epochs, "epochs": []}

    monkeypatch.setattr(cg, "optimize_group", optimize)
    capped = cg.run(steps=3, group_size=2, epochs=2, max_optimizer_steps=3)
    assert calls == [2, 1]
    assert capped["optimizer_steps"] == 3
    assert capped["rollouts"] == 6
    assert [row["allowed_epochs"] for row in capped["history"]] == [2, 1, 0]
    zero = cg.run(steps=2, group_size=2, max_optimizer_steps=0)
    assert zero["optimizer_steps"] == 0 and zero["rollouts"] == 4
    with pytest.raises(ValueError, match="cap"):
        cg.run(steps=1, group_size=2, max_optimizer_steps=-1)
