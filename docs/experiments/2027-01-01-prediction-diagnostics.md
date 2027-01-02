# Prediction concentration and cross-task control — January 1, 2027

Reanalyze the three saved December 31 development runs, without training or
selecting a new split:

```sh
OPENBLAS_NUM_THREADS=1 python -m sciforge.prediction_diagnostics \
  docs/experiments/2026-12-31-replicate-*.json \
  > docs/experiments/2027-01-01-prediction-diagnostics.json
```

The [raw output](2027-01-01-prediction-diagnostics.json) audits saved predictions,
reports exact numeric prediction concentration, and compares each prediction
against each of the other 15 tasks (240 off-diagonal assignments per policy).
This is the expected outcome of uniformly selecting a prediction from another
case, not a new model run or a test of shuffled input inference. Invalid
exported predictions remain invalid, and the denominator includes them.
The cross-task assignments are dependent, so 240 is not an effective sample size.

| Training seed | Frozen distinct / modal share | RL distinct / modal share (range) | RL matched minus cross-task conductivity recovery |
|---|---:|---:|---:|
| 202700 | 2 / 75% | 2–3 / 68.75–75% | −2.08 to −1.67 pp |
| 202703 | 4 / 50% | 3 / 62.5% | −2.50 pp |
| 202706 | 2 / 75% | 2 / 75% | 0 pp |

No continuation arm on this split had higher conductivity recovery with its
actual task-prediction alignment than with the off-diagonal control. This is
consistent with weak task discrimination, but not proof that the network
ignores prompts. Exact numeric diversity does not itself measure reasoning.
A known-PDE analytic inversion given the same six-decimal public numeric
inputs as the SFT prompt recovered 16/16 cases when scored against original
full-precision tasks. It still has domain-equation knowledge that the neural
model does not, but the rounded input precision is not the limiting factor
for these cases. No held-out label is used to generate the analytical proposal.

Next: use a fresh development split and train-only constants, then test
input sensitivity by perturbing one physical parameter at a time while
retaining the same evaluation rules. Do not use this development diagnostic
to choose a final test set or claim a general failure of reinforcement learning.
