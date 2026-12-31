"""Opt-in multi-epoch clipped group-relative training on inverse heat tasks."""
import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from .benchmark import task_from_prompt
from .checkpoint import load_policy, save_policy
from .clipped_objective import clipped_objective
from .environment import evaluate_proposal
from .generate import generate
from .grpo import advantages
from .rollout_replay import behavior_log_probs, replay_log_probs, sample_completion
from .scientific_sft import CONTEXT, VOCAB, encode, prompt
from .tiny_transformer import TinyTransformer, TransformerConfig


def frozen_reference(model):
    """Take a separate snapshot of the initial policy and disable its gradients."""
    return deepcopy(model).eval().requires_grad_(False)


def score_completion(row, completion):
    """Only EOS-terminated, numerically valid conductivity answers can earn reward."""
    value = math.nan
    if completion.terminated and completion.token_ids[-1] == VOCAB.index("\n"):
        try:
            value = float("".join(VOCAB[token] for token in completion.token_ids[:-1]))
        except ValueError:
            pass
    return evaluate_proposal(task_from_prompt(row["task"]), value)


def optimize_group(model, reference, optimizer, samples, rewards, *, epochs, epsilon, beta):
    """Reuse a fixed behavior group; only current-policy scores change each epoch."""
    if epochs < 1 or len(samples) < 2 or len(samples) != len(rewards):
        raise ValueError("Need positive epochs and one reward per rollout in a group of at least two")
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be finite and in (0, 1)")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if model is reference or any(p.requires_grad for p in reference.parameters()):
        raise ValueError("Expected a separate frozen reference policy")
    current, mask = replay_log_probs(model, samples)
    old = behavior_log_probs(samples, current)
    reward_tensor = current.new_tensor(rewards)
    if not torch.isfinite(reward_tensor).all():
        raise ValueError("Rewards must be finite")
    relative = advantages(reward_tensor)
    initial_error = float((current.detach()[mask] - old[mask]).abs().max())
    signal = bool(reward_tensor.max() > reward_tensor.min())
    stats = {"nonconstant_rewards": signal, "initial_max_log_ratio_error": initial_error,
             "optimizer_steps": 0, "epochs": []}
    # Keep the on-policy baseline's no-signal skip semantics, even with KL.
    if not signal:
        return stats
    with torch.no_grad():
        reference_scores, reference_mask = replay_log_probs(reference, samples)
    if not torch.equal(mask, reference_mask):
        raise ValueError("Current and reference completion masks differ")
    for epoch in range(epochs):
        if epoch:
            current, _ = replay_log_probs(model, samples)
        loss, diagnostics = clipped_objective(
            current, old, reference_scores, relative, mask, epsilon=epsilon, beta=beta,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in model.parameters()):
            raise ValueError("Nonfinite policy gradient")
        optimizer.step()
        stats["optimizer_steps"] += 1
        stats["epochs"].append({"loss": float(loss.detach()),
                                **{key: float(val) for key, val in diagnostics.items()}})
    return stats


def run(*, steps=10, group_size=8, epochs=2, seed=44, checkpoint=None,
        output_checkpoint=None, epsilon=0.2, beta=0.04, max_tokens=12,
        max_optimizer_steps=None):
    if min(steps, epochs, max_tokens) < 1 or group_size < 2 or seed < 0:
        raise ValueError("Expected positive budgets, at least two rollouts, and nonnegative seed")
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be finite and in (0, 1)")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if max_optimizer_steps is not None and (type(max_optimizer_steps) is not int or max_optimizer_steps < 0):
        raise ValueError("Optimizer step cap must be a nonnegative integer")
    if (checkpoint is not None and output_checkpoint is not None
            and Path(checkpoint).resolve() == Path(output_checkpoint).resolve()):
        raise ValueError("Output checkpoint must not overwrite the frozen starting policy")
    torch.manual_seed(seed)
    if checkpoint is None:
        model = TinyTransformer(TransformerConfig(len(VOCAB), context_length=CONTEXT,
                                                  n_embd=32, n_heads=4, n_layers=1))
    else:
        model = load_policy(checkpoint, VOCAB)
    if model.config.context_length < CONTEXT:
        raise ValueError("Checkpoint context is too short for scientific prompts")
    model.eval()
    reference = frozen_reference(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    updates = 0
    for row in generate(steps, seed):
        samples = [sample_completion(model, encode(prompt(row)), max_tokens=max_tokens,
                                     eos_id=VOCAB.index("\n")) for _ in range(group_size)]
        scores = [score_completion(row, sample) for sample in samples]
        rewards = [score["reward"] for score in scores]
        allowed_epochs = epochs if max_optimizer_steps is None else min(
            epochs, max_optimizer_steps - updates
        )
        if allowed_epochs:
            stats = optimize_group(model, reference, optimizer, samples, rewards,
                                   epochs=allowed_epochs, epsilon=epsilon, beta=beta)
        else:
            # Still sample every scheduled rollout, so the rollout budget is matched.
            stats = {"nonconstant_rewards": max(rewards) > min(rewards),
                     "initial_max_log_ratio_error": None, "optimizer_steps": 0, "epochs": []}
        stats["allowed_epochs"] = allowed_epochs
        updates += stats["optimizer_steps"]
        history.append({**stats, "mean_reward": sum(rewards) / group_size,
                        "valid_rollouts": sum(score["valid"] for score in scores),
                        "terminated_rollouts": sum(sample.terminated for sample in samples)})
    if output_checkpoint is not None:
        save_policy(model, output_checkpoint, VOCAB)
    return {"train_seed": seed, "steps": steps, "group_size": group_size, "epochs": epochs,
            "epsilon": epsilon, "beta": beta, "max_tokens": max_tokens,
            "rollouts": steps * group_size, "max_optimizer_steps": max_optimizer_steps,
            "optimizer_steps": sum(item["optimizer_steps"] for item in history),
            "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-checkpoint")
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--max-optimizer-steps", type=int)
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False))


if __name__ == "__main__":
    main()
