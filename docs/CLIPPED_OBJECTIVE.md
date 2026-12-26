# Clipped group-relative objective

This standalone PyTorch primitive prepares the next GRPO experiment without changing the existing on-policy baseline. It uses token-level importance ratios, signed clipped advantages, a sampled reference KL estimator, and equal weighting of rollouts regardless of completion length. Padding and prompt tokens must be excluded by the caller. Old and reference log probabilities and advantages are detached.

Run: `pytest -q tests/test_clipped_objective.py`.

The rollout replay module now stores immutable sampled token IDs and behavior log probabilities, including EOS. It recomputes differentiable token probabilities by teacher forcing, with padding masks and no prompt-token loss. Sampling and replay require evaluation mode to disable dropout; evaluation mode still permits gradients during replay. Tests check sampled/replayed probability agreement and objective integration.

The opt-in `sciforge.clipped_grpo` trainer now connects these primitives. It freezes a copy of the initial policy, samples fresh groups, and performs multiple epochs against fixed behavior scores. Constant-reward groups skip all optimization, including KL, to match the existing baseline's no-signal behavior. Logs report rollout and optimizer budgets separately, plus per-epoch pre-update diagnostics.

For a matched pilot, start from one SFT checkpoint (training seed 42, validation seed 43):

```sh
python -m sciforge.grpo --seed 44 --steps 10 --group-size 8 --checkpoint sft.pt --output-checkpoint onpolicy.pt
python -m sciforge.clipped_grpo --seed 44 --steps 10 --group-size 8 --epochs 2 --checkpoint sft.pt --output-checkpoint clipped.pt
python -m sciforge.compare_policies onpolicy.pt clipped.pt --eval-seed 9001
```

Evaluate both against the frozen SFT checkpoint too. These arms match task and rollout budgets but not optimizer steps; report both and reserve the evaluation seed from training, validation, and checkpoint selection. This implementation remains an educational experiment and does not demonstrate performance gains.
