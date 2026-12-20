# Supervised-to-RL initialization

Create a local supervised checkpoint and initialize the group-relative policy from it:

```bash
mkdir -p checkpoints
python -m sciforge.scientific_sft --checkpoint checkpoints/sft.pt
python -m sciforge.grpo --checkpoint checkpoints/sft.pt --seed 44
```

The checkpoint contains architecture metadata, vocabulary and model weights, not optimizer
state. Loading uses PyTorch weights-only mode and validates vocabulary and version.
Use trusted local checkpoints; weights-only loading is not a complete security sandbox.

This is initialization, not a performance comparison or a full GRPO implementation.
The RL seed above differs from the default SFT training and evaluation seeds.
Future comparisons must freeze the original supervised weights, reserve a separate
held-out dataset, and evaluate both policies on identical cases and decoding budgets.
