# Non-LLM benchmark controls

Run:

```bash
python -m sciforge.benchmark --count 100 --seed 2026 --tolerance 0.05
pytest -q tests/test_benchmark.py
```

The benchmark compares a midpoint guess, a seeded uniform random guess, and an
analytical inverse solution. All receive identical public tasks; reference
conductivities are used only for evaluation. Report mean reward, mean probe
temperature error, success rate at the specified tolerance, and mean absolute
conductivity error.

The analytical control accounts for the default 31-node interpolation used by
the simulator. It is deliberately solver-aware, not an LLM or a learned policy.
The simple inverse task is analytically solvable; matching this baseline is a
pipeline sanity check, not evidence of novel scientific reasoning. Future tasks
should introduce noisy observations, multiple unknowns and constrained design.

Use distinct seeds for training and final evaluation, and freeze the test
configuration before tuning models. No empirical benchmark results are claimed
in this document.
