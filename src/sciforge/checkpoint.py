"""Versioned, weights-only checkpoints for scientific policies."""
from dataclasses import asdict

import torch

from .tiny_transformer import TinyTransformer, TransformerConfig


def save_policy(model, path, vocab):
    torch.save({"version": 1, "config": asdict(model.config),
                "vocab": vocab, "weights": model.state_dict()}, path)


def load_policy(path, vocab):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1 or payload["vocab"] != vocab:
        raise ValueError("Incompatible checkpoint version or vocabulary")
    config = TransformerConfig(**payload["config"])
    if config.vocab_size != len(vocab):
        raise ValueError("Checkpoint vocabulary size mismatch")
    model = TinyTransformer(config)
    model.load_state_dict(payload["weights"], strict=True)
    return model
