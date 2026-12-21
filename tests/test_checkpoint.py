import pytest


def test_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    from sciforge.checkpoint import load_policy, save_policy
    from sciforge.scientific_sft import VOCAB
    from sciforge.tiny_transformer import TinyTransformer, TransformerConfig

    model = TinyTransformer(TransformerConfig(len(VOCAB)))
    path = tmp_path / "policy.pt"
    save_policy(model, path, VOCAB)
    restored = load_policy(path, VOCAB)
    x = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(x)[0], restored(x)[0])
    with pytest.raises(ValueError):
        load_policy(path, VOCAB[::-1])


def test_supervised_checkpoint_initializes_rl(tmp_path):
    pytest.importorskip("torch")
    from sciforge.grpo import run as run_rl
    from sciforge.scientific_sft import run as run_sft

    path = tmp_path / "sft.pt"
    run_sft(count=2, test_count=1, steps=1, checkpoint=path)
    assert path.exists()
    history = run_rl(steps=1, group_size=2, checkpoint=path)
    assert len(history) == 1
