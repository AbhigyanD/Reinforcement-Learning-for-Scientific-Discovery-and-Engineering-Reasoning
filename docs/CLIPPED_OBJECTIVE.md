# Clipped group-relative objective

This standalone PyTorch primitive prepares the next GRPO experiment without changing the existing on-policy baseline. It uses token-level importance ratios, signed clipped advantages, a sampled reference KL estimator, and equal weighting of rollouts regardless of completion length. Padding and prompt tokens must be excluded by the caller. Old and reference log probabilities and advantages are detached.

Run: `pytest -q tests/test_clipped_objective.py`.

The rollout replay module now stores immutable sampled token IDs and behavior log probabilities, including EOS. It recomputes differentiable token probabilities by teacher forcing, with padding masks and no prompt-token loss. Sampling and replay require evaluation mode to disable dropout; evaluation mode still permits gradients during replay. Tests check sampled/replayed probability agreement and objective integration.

Next: freeze a reference checkpoint, wire the replay and clipped loss into a multi-epoch trainer, and compare against the existing on-policy baseline on identical untouched cases. This module alone does not implement a complete GRPO trainer or demonstrate performance gains.
