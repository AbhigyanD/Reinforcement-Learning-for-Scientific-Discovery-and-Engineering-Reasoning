# Scientific supervised baseline

Run with the optional PyTorch dependency:

```bash
pip install -e ".[dev,torch]"
python -m sciforge.scientific_sft --count 128 --test-count 32 --steps 100
pytest -q tests/test_scientific_sft.py
```

The tiny randomly initialized decoder learns to emit a conductivity number from
a fixed-order serialization of public task fields. Prompt and padding targets
are masked with the cross-entropy ignore index (-100). Greedy decoding requires
a newline terminator; invalid answers receive zero reward. Training and held-out
tasks use distinct generator seeds. The reported success rate includes invalid
outputs in its denominator and uses a 0.05 temperature-error tolerance.

This is supervised training from scratch, not fine-tuning a pretrained model.
The synthetic problem has an analytical solution and does not establish
scientific reasoning ability. No measured results are asserted here. Compare
against the analytical and random controls on the same held-out seed before
introducing RL. Use a separate validation split for hyperparameter selection.
