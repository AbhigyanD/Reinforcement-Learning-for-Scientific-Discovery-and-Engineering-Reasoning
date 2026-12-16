# Tiny PyTorch transformer baseline

This is a **learning milestone**, not an LLM trained for scientific discovery.

The implementation contains learned token/position embeddings, multi-head causal self-attention,
pre-layer-norm residual transformer blocks, a feed-forward network, a next-token cross-entropy
objective, autoregressive sampling, and a minimal AdamW training loop.

## Run

```bash
python -m pip install -e ".[dev,torch]"
pytest -q tests/test_tiny_transformer.py
python -m sciforge.train_tiny --steps 50 --seed 42
```

The training example uses artificially repeated text to test optimization mechanics;
it must **never** be cited as evidence of improved scientific reasoning. It does
not yet use the heat-conduction simulation tasks.

## What the tests cover

- Shape and differentiable loss / gradients.
- Causal attention: changes to future tokens do not change earlier logits.
- Sampling outputs and preservation of the module's training mode.
- Invalid model dimensions or inconsistent input/target dimensions.
- A deterministic sanity check that a tiny synthetic training run reduces training loss.

## Next experiments

1. Implement a tokenizer and scientific problem serialization, with train/test leakage controls.
2. Introduce a supervised baseline using the generated heat-inverse dataset.
3. Benchmark correctness and failure rates with the existing programmatic physics reward.
4. Only then experiment with RLVR/GRPO; include non-RL baselines and matched compute budgets.

### Reproducibility

The toy training seed controls Python, NumPy and PyTorch RNG on CPU. Hardware
and library differences may affect exact floating-point results. Avoid claiming
cross-machine bitwise reproducibility.
