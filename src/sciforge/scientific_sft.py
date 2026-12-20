"""Answer-only supervised training on synthetic heat inverse problems."""
import argparse
import json

import torch

from .benchmark import task_from_prompt
from .checkpoint import save_policy
from .environment import evaluate_proposal
from .generate import generate
from .tiny_transformer import TinyTransformer, TransformerConfig

VOCAB = "\n0123456789.-|="
CONTEXT = 128


def prompt(row: dict) -> str:
    p = row["task"]
    fields = ("length", "heat_source", "left_temp", "right_temp",
              "probe_fraction", "observed_temp")
    values = [p[key] for key in fields] + p["allowed_conductivity"]
    return "|".join(f"{value:.6f}" for value in values) + "="


def encode(text: str) -> list[int]:
    return [VOCAB.index(char) for char in text]


def example(row: dict) -> tuple[list[int], list[int]]:
    prefix = prompt(row)
    answer = f'{row["reference_conductivity"]:.4f}\n'
    ids = encode(prefix + answer)
    x, y = ids[:-1], ids[1:]
    y[:len(prefix) - 1] = [-100] * (len(prefix) - 1)
    if len(x) > CONTEXT:
        raise ValueError("Example exceeds context")
    return x, y


def batch(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    examples = [example(row) for row in rows]
    width = max(len(x) for x, _ in examples)
    return (
        torch.tensor([x + [0] * (width - len(x)) for x, _ in examples]),
        torch.tensor([y + [-100] * (width - len(y)) for _, y in examples]),
    )


@torch.no_grad()
def predict(model: TinyTransformer, row: dict) -> float:
    ids = torch.tensor([encode(prompt(row))])
    answer = ""
    for _ in range(12):
        logits, _ = model(ids)
        token = int(logits[0, -1].argmax())
        char = VOCAB[token]
        if char == "\n":
            break
        answer += char
        ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
    else:
        return float("nan")
    try:
        return float(answer)
    except ValueError:
        return float("nan")


def run(count: int = 128, test_count: int = 32, steps: int = 100,
        seed: int = 42, checkpoint=None) -> dict:
    if min(count, test_count, steps) < 1 or seed < 0:
        raise ValueError("Counts and steps must be positive; seed must be nonnegative")
    torch.manual_seed(seed)
    train_rows = generate(count, seed)
    test_rows = generate(test_count, seed + 1)
    model = TinyTransformer(TransformerConfig(len(VOCAB), context_length=CONTEXT,
                                              n_embd=32, n_heads=4, n_layers=1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for _ in range(steps):
        indices = torch.randint(count, (min(16, count),)).tolist()
        x, y = batch([train_rows[i] for i in indices])
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if checkpoint is not None:
        save_policy(model, checkpoint, VOCAB)
    model.eval()
    scores = []
    for row in test_rows:
        k = predict(model, row)
        scores.append(evaluate_proposal(task_from_prompt(row["task"]), k))
    return {
        "seed": seed, "train_count": count, "test_count": test_count,
        "steps": steps, "initial_loss": losses[0], "final_loss": losses[-1],
        "mean_reward": sum(s["reward"] for s in scores) / test_count,
        "valid_rate": sum(s["valid"] for s in scores) / test_count,
        "success_rate": sum(s["valid"] and s["error"] <= 0.05
                            for s in scores) / test_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--test-count", type=int, default=32)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    print(json.dumps(run(args.count, args.test_count, args.steps, args.seed, args.checkpoint),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
