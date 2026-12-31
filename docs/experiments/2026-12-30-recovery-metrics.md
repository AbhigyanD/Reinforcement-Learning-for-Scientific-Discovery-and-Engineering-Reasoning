# Parameter recovery reporting smoke run (December 30, 2026)

The comparator now reports two different full-denominator rates:

- Existing success_rate: valid proposal with probe temperature error <= 0.05.
- conductivity_recovery_rate: valid proposal with relative conductivity error
  <= 0.10 by default. Invalid responses fail both rates and have null errors.

Relative and absolute error means are conditional on valid proposals;
paired error deltas are conditional on jointly valid proposals. The report
includes the corresponding counts and paired recovery gains/losses.
Optional case records preserve the same task ID, reference value, prediction,
errors and both pass flags for each arm. The reference is for evaluation
only, never an input to decoding. Training reward is unchanged.

## Development smoke run

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m sciforge.grpo_experiment --sft-count 32 --validation-count 8 \
  --sft-steps 40 --rl-steps 4 --group-size 4 --eval-count 16 \
  --eval-seed 20261230 --include-cases
```

See the [raw report](2026-12-30-recovery-metrics.json). All four policies
(frozen SFT and three RL arms) passed both thresholds on 2/16 cases, the
same two case IDs (2 and 5); 15/16 were valid in each arm. All continuation
arms sampled 16 rollouts, but optimizer updates were 4, 4 and 8.
Mean reward and mean conductivity accuracy did not improve over frozen SFT.
This is an exploratory smoke run of the reporting pipeline, not a statistical
comparison or evidence of general RL effectiveness. Reserve a new final
evaluation seed, and do not reinterpret December 28 aggregate-only results.
