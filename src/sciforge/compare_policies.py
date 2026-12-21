"""Compare two heat inverse policy checkpoints under one matched greedy decode budget.

Example: python -m sciforge.compare_policies sft.pt rl.pt --eval-seed 9001
Choose an evaluation seed unused during training, validation, or checkpoint selection.
"""

import argparse
import json
import math
from statistics import mean

import torch

from .benchmark import task_from_prompt
from .checkpoint import load_policy
from .environment import evaluate_proposal
from .generate import generate
from .scientific_sft import VOCAB, encode, prompt


@torch.inference_mode()
def decode(model, row: dict, max_tokens: int) -> tuple[float, bool]:
    ids = torch.tensor([encode(prompt(row))], device=next(model.parameters()).device)
    chars = []
    budget = min(max_tokens, model.config.context_length - ids.size(1) + 1)
    if budget < 1:
        raise ValueError("Evaluation prompt exceeds checkpoint context length")
    for _ in range(budget):
        logits, _ = model(ids)
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        char = VOCAB[int(token.item())]
        if char == "\n":
            try:
                return float("".join(chars)), True
            except ValueError:
                return math.nan, True
        chars.append(char)
        ids = torch.cat((ids, token), dim=1)
    return math.nan, False


def _results(model, rows, max_tokens: int, tolerance: float) -> list[dict]:
    model.eval()
    results = []
    for row in rows:
        value, terminated = decode(model, row, max_tokens)
        score = evaluate_proposal(task_from_prompt(row["task"]), value)
        results.append({
            "terminated": terminated,
            "valid": score["valid"],
            "success": score["valid"] and score["error"] <= tolerance,
            "reward": score["reward"],
            "probe_error": score["error"],
            "conductivity_error": (
                abs(value - row["reference_conductivity"]) if score["valid"] else None
            ),
        })
    return results


def _summarize(results: list[dict]) -> dict:
    valid = [row for row in results if row["valid"]]
    return {
        "terminated_rate": mean(row["terminated"] for row in results),
        "valid_rate": mean(row["valid"] for row in results),
        "success_rate": mean(row["success"] for row in results),
        "mean_reward": mean(row["reward"] for row in results),
        "mean_probe_error_valid": mean(row["probe_error"] for row in valid) if valid else None,
        "mean_conductivity_error_valid": (
            mean(row["conductivity_error"] for row in valid) if valid else None
        ),
    }


def compare(
    frozen_checkpoint, candidate_checkpoint, *, eval_seed: int, count: int = 100,
    max_tokens: int = 12, tolerance: float = 0.05,
) -> dict:
    """Use a seed absent from both training runs and any checkpoint selection."""
    if count < 1 or max_tokens < 1 or eval_seed < 0:
        raise ValueError("Expected positive count and decode budget and nonnegative eval seed")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected finite positive probe tolerance")
    frozen = load_policy(frozen_checkpoint, VOCAB)
    candidate = load_policy(candidate_checkpoint, VOCAB)
    if frozen.config != candidate.config:
        raise ValueError("Expected matching model architectures and context lengths")
    rows = generate(count, eval_seed)
    before = _results(frozen, rows, max_tokens, tolerance)
    after = _results(candidate, rows, max_tokens, tolerance)
    pairs = list(zip(before, after, strict=True))
    jointly_valid = [(a, b) for a, b in pairs if a["valid"] and b["valid"]]
    return {
        "eval_seed": eval_seed,
        "count": count,
        "decode": {"method": "greedy", "max_tokens": max_tokens},
        "probe_tolerance": tolerance,
        "frozen": _summarize(before),
        "candidate": _summarize(after),
        "paired_candidate_minus_frozen": {
            "mean_reward_delta": mean(b["reward"] - a["reward"] for a, b in pairs),
            "new_successes": sum(not a["success"] and b["success"] for a, b in pairs),
            "lost_successes": sum(a["success"] and not b["success"] for a, b in pairs),
            "jointly_valid_count": len(jointly_valid),
            "mean_conductivity_error_delta_jointly_valid": (
                mean(b["conductivity_error"] - a["conductivity_error"] for a, b in jointly_valid)
                if jointly_valid else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen_checkpoint")
    parser.add_argument("candidate_checkpoint")
    parser.add_argument("--eval-seed", type=int, required=True, help="Use an untouched test seed")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()
    result = compare(
        args.frozen_checkpoint, args.candidate_checkpoint, eval_seed=args.eval_seed,
        count=args.count, max_tokens=args.max_tokens, tolerance=args.tolerance,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
