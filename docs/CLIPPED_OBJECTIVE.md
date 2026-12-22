# Clipped group-relative objective

This standalone PyTorch primitive prepares the next GRPO experiment without changing the existing on-policy baseline. It uses token-level importance ratios, signed clipped advantages, a sampled reference KL estimator, and equal weighting of rollouts regardless of completion length. Padding and prompt tokens must be excluded by the caller. Old and reference log probabilities and advantages are detached.

Run: `pytest -q tests/test_clipped_objective.py`.

Next: store sampled token IDs and old log probabilities, freeze a reference checkpoint, recompute current log probabilities over several optimization epochs, and compare with the existing on-policy baseline on identical untouched cases. This module alone does not implement a complete GRPO trainer or demonstrate performance gains.
