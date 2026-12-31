# GRPO ablation runner

The experiment runner creates one supervised checkpoint and starts three
continuation arms from the same initial weights: the on-policy baseline,
a one-epoch clipped objective and a two-epoch clipped objective. It uses
the same task seed and rollout budget in each arm, with a distinct
untouched evaluation seed. The temporary checkpoints are removed on exit.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m sciforge.grpo_experiment \
  --sft-seed 42 --rl-seed 44 --eval-seed 9002 --eval-count 32 > report.json
```

The JSON report preserves the seed split, configuration, PyTorch version,
SFT validation metrics, each arm's actual rollout and optimizer budgets,
skipped groups, and matched held-out evaluation versus frozen SFT.
The runner does not label any result as improved or statistically significant.

The one-epoch clipped arm controls for reuse within the clipped objective;
it is not equivalent to the on-policy baseline, which has no reference KL.
Equal rollout budgets do not establish equal compute budgets, and constant
reward groups may skip different numbers of updates. A separate experiment
with matched actual optimizer updates and repeated independent seeds is still
needed. The prior pilot's seed 9001 is exploratory; do not reuse that set as a
final test after seeing its scores. Reserve a new evaluation seed before any
final comparison.

## Exploratory run

See the [December 28 CPU ablation](experiments/2026-12-28-ablation.md) and its [raw report](experiments/2026-12-28-ablation.json). It is a reproducible negative result, not a performance claim.

The [December 29 probe-tolerance diagnostic](experiments/2026-12-29-probe-diagnostics.md)
shows why a passing temperature error need not imply accurate conductivity.
Keep the original metric for comparability; report parameter error separately.

## Separate recovery metric and matched cases (schema version 2)

Reports preserve the legacy probe success rate and now include conductivity
recovery rate (relative error <= 10%), valid counts, paired recovery changes,
and relative conductivity error. Invalid outputs fail both rates. Use
`--include-cases` to export matched rows for subsequent paired analysis.
The standalone comparator also accepts `--relative-tolerance` to change
the recovery threshold; compare reports only at the same thresholds.
See the [December 30 smoke run](experiments/2026-12-30-recovery-metrics.md).

## Repeated training and matched-update development protocol

See [the December 31 three-seed report](experiments/2026-12-31-matched-suite.md)
for the actual CPU results, baseline comparison, exact command, case exports,
and scope limitations. `sciforge.multiseed` enforces disjoint training seeds
with one shared evaluation split, and `sciforge.paired_analysis` independently
audits each report. The `--match-optimizer-updates` flag caps clipped updates
at the on-policy arm's actual budget; inspect the budget audit, since a cap
alone cannot guarantee every arm reaches it.
