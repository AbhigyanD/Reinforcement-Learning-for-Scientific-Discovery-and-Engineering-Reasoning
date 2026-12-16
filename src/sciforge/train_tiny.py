"""CPU-friendly character language-model training sanity check.

Run: python -m sciforge.train_tiny --steps 50 --seed 42
Uses toy repeating text, NOT a scientific reasoning benchmark.
"""
import argparse
import random

import numpy as np
import torch

from .tiny_transformer import TinyTransformer, TransformerConfig


def train(steps: int = 50, seed: int = 42, context_length: int = 16,
          batch_size: int = 16, learning_rate: float = 3e-3) -> list[float]:
    if steps < 1 or context_length < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("steps, context_length, batch_size and learning_rate must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    text = "heat flows from hot to cold. " * 120
    chars = sorted(set(text))
    ids = {char: index for index, char in enumerate(chars)}
    token_ids = torch.tensor([ids[char] for char in text], dtype=torch.long)
    if len(token_ids) <= context_length:
        raise ValueError("Corpus must exceed context length")
    config = TransformerConfig(vocab_size=len(chars), context_length=context_length,
                               n_embd=32, n_heads=4, n_layers=1)
    model = TinyTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        starts = torch.randint(0, len(token_ids) - context_length, (batch_size,))
        offsets = torch.arange(context_length)
        x = token_ids[starts[:, None] + offsets]
        y = token_ids[starts[:, None] + offsets + 1]
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    losses = train(steps=args.steps, seed=args.seed)
    print(f"steps={len(losses)} initial_loss={losses[0]:.4f} final_loss={losses[-1]:.4f}")


if __name__ == "__main__":
    main()
