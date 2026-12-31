# Three-seed matched-budget development experiment — December 31, 2026

## Reproduce

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m sciforge.multiseed --start-seed 202700 --repetitions 3 \
  --eval-seed 20261231 --sft-count 32 --validation-count 8 \
  --sft-steps 40 --rl-steps 4 --group-size 4 --eval-count 16 \
  --match-optimizer-updates --include-cases > suite.json
```

The [suite manifest](2026-12-31-matched-suite.json) contains the summary, budget
audit and paths to all three complete replicate reports (compact JSON, with
case-level predictions). Training/validation/RL seeds are disjoint between
replicates; all use one shared 16-case evaluation split with a recorded content
fingerprint. This is a development split, not a final test set.

Within each replicate, all three continuation arms sampled 16 rollouts. Their
actual optimizer steps were matched: 4, 3 and 3 respectively across the three
replicates. The clipped arms use a cap based on the on-policy arm's realized
update count, and continue to sample after reaching the cap. Matching updates
and rollouts does not guarantee identical FLOPs, token lengths or trajectories.

| Arm | Probe success change (percentage points) | Conductivity recovery change (percentage points) | Mean reward change |
|---|---:|---:|---:|
| On-policy RL | +2.08 | -2.08 | +0.00136 |
| Clipped, one epoch | +2.08 | -2.08 | +0.00136 |
| Clipped, two epochs | +2.08 | -2.08 | +0.00152 |

Each row is the mean within-replicate change from frozen SFT (three independent
training runs, not 48 independent training replicates). Recovery changes are
[-6.25, 0, 0] percentage points in all arms. Probe success changes are
[0, +6.25, 0]. Small, mixed, exploratory results; no demonstrated scientific
reasoning or parameter-recovery improvement.

## Non-model controls

```sh
OPENBLAS_NUM_THREADS=1 python -m sciforge.benchmark --count 16 --seed 20261231
```

On the same full-precision generated split, the [baseline report](2026-12-31-baselines.json)
shows midpoint 5/16 probe passes and 2/16 recoveries, random 5/16 probe passes
and 4/16 recoveries, analytical inversion 16/16 for both. The analytic solution
uses the known PDE and corrects for grid interpolation; it is an upper-bound
sanity check, not an LLM competitor with equivalent input representation.
The neural model sees rounded prompt text; the baseline sees full precision.

## Audit and next steps

The tests independently re-score saved case predictions, verify fingerprints,
recompute aggregate values, and compare effective training budgets. For one
run, use `python -m sciforge.paired_analysis report.json` on a replicate JSON
to obtain case bootstrap intervals, exact paired tests and stratified counts.
These intervals are conditional on a single training run; the suite summary
separately reports across-training-seed variation. On the December 30 report,
all three arms have zero discordant recovery outcomes and a degenerate
case-resampling interval [0, 0], which is not strong evidence of equivalence.

Before any final result, preregister an independent test split and increase
training and evaluation budgets. Include non-model baselines, report token
and wall-clock costs, and avoid after-the-fact selection of promising seeds.
