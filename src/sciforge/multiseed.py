"""Repeated-training experimental protocol with one shared untouched evaluation split."""


def seed_plan(start_seed: int, repetitions: int, eval_seed: int) -> list[dict]:
    """Allocate disjoint train, validation and continuation seeds across replicates."""
    if min(start_seed, eval_seed) < 0 or repetitions < 1:
        raise ValueError("Expected nonnegative seeds and positive repetitions")
    plans = [{"sft_seed": start_seed + i * 3, "rl_seed": start_seed + i * 3 + 2,
              "eval_seed": eval_seed} for i in range(repetitions)]
    train_seeds = set(range(start_seed, start_seed + 3 * repetitions))
    if eval_seed in train_seeds:
        raise ValueError("Evaluation seed overlaps a train or validation seed")
    return plans
