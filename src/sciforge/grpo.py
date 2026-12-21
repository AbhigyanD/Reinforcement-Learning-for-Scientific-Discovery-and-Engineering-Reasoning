"""Minimal on-policy grouped policy-gradient baseline with physics rewards.

One optimizer step per fresh rollout group; no clipping or reference KL.
This is a GRPO-inspired ablation, not full production GRPO.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import torch

from .benchmark import task_from_prompt
from .checkpoint import load_policy, save_policy
from .environment import evaluate_proposal
from .generate import generate
from .scientific_sft import CONTEXT, VOCAB, encode, prompt
from .tiny_transformer import TinyTransformer, TransformerConfig


def advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Normalize within a group; constant rewards produce zero advantages."""
    centered = rewards - rewards.mean()
    return centered / rewards.std(unbiased=False).clamp_min(1e-6)


class Rollout(NamedTuple):
    log_prob: torch.Tensor
    reward: float
    valid: bool
    terminated: bool


def rollout(model, row, max_tokens=12) -> Rollout:
    ids = torch.tensor([encode(prompt(row))], device=next(model.parameters()).device)
    log_probs = []
    answer = ""
    terminated = False
    for _ in range(min(max_tokens, model.config.context_length - ids.size(1) + 1)):
        logits, _ = model(ids)
        dist = torch.distributions.Categorical(logits=logits[0, -1])
        token = dist.sample()
        log_probs.append(dist.log_prob(token))
        char = VOCAB[int(token)]
        if char == "\n":
            terminated = True
            break
        answer += char
        ids = torch.cat((ids, token.reshape(1, 1)), dim=1)
    try:
        k = float(answer) if terminated else float("nan")
    except ValueError:
        k = float("nan")
    score = evaluate_proposal(task_from_prompt(row["task"]), k)
    return Rollout(torch.stack(log_probs).mean(), score["reward"], score["valid"], terminated)


def group_loss(log_probs, rewards):
    """Detached group-relative advantages prevent gradients through rewards."""
    return -(log_probs * advantages(rewards.detach())).mean()


def run(steps=10, group_size=8, seed=42, checkpoint=None, output_checkpoint=None):
    if steps < 1 or group_size < 2:
        raise ValueError("Need positive steps and at least two rollouts per group")
    if (
        output_checkpoint is not None
        and checkpoint is not None
        and Path(output_checkpoint).resolve() == Path(checkpoint).resolve()
    ):
        raise ValueError("Output checkpoint must not overwrite the frozen starting policy")
    torch.manual_seed(seed)
    rows = generate(steps, seed)
    if checkpoint is None:
        model = TinyTransformer(TransformerConfig(len(VOCAB), context_length=CONTEXT,
                                                  n_embd=32, n_heads=4, n_layers=1))
    else:
        model = load_policy(checkpoint, VOCAB)
        if model.config.context_length < CONTEXT:
            raise ValueError("Checkpoint context is too short for scientific prompts")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    for row in rows:
        samples = [rollout(model, row) for _ in range(group_size)]
        logs = torch.stack([sample.log_prob for sample in samples])
        rewards = logs.new_tensor([sample.reward for sample in samples])
        loss = group_loss(logs, rewards)
        has_signal = bool(rewards.max() > rewards.min())
        if has_signal:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        history.append({"mean_reward": float(rewards.mean()),
                        "nonzero_rewards": int((rewards > 0).sum()),
                        "reward_std": float(rewards.std(unbiased=False)),
                        "nonconstant_rewards": has_signal,
                        "valid_rollouts": sum(sample.valid for sample in samples),
                        "terminated_rollouts": sum(sample.terminated for sample in samples),
                        "loss": float(loss.detach())})
    if output_checkpoint is not None:
        save_policy(model, output_checkpoint, VOCAB)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-checkpoint", default=None)
    args = parser.parse_args()
    history = run(args.steps, args.group_size, args.seed, args.checkpoint, args.output_checkpoint)
    print(json.dumps(history, allow_nan=False))


if __name__ == "__main__":
    main()
