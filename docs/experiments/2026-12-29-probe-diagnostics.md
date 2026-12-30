# Probe tolerance is not conductivity accuracy (December 29, 2026)

The inverse heat task is structurally identifiable, but the finite probe
tolerance permits a range of conductivities. A model can pass the probe
temperature criterion without recovering the hidden parameter accurately.

For a unit rod, boundary temperatures 20 and 30, midpoint probe, heat
source 2.1 and reference conductivity 9.5, a guess of 5 has approximately
47% relative conductivity error. Yet the numerical verifier gives a probe
error of 0.02487 (below 0.05) and reward 0.9515. This is now a regression test.

## Development-set diagnostic

Run the deterministic diagnostic using the full-precision generated public
task, not the six-decimal model prompt:

```sh
OPENBLAS_NUM_THREADS=1 python -m sciforge.probe_diagnostics \
  --count 1000 --seed 20261229 --tolerance 0.05
```

The [raw report](2026-12-29-probe-diagnostics.json) records:

- Median passing conductivity interval width: 1.367; 90th percentile: 4.639.
- 350/1000 tasks admit a passing interval at least 2 conductivity units wide.
- A constant guess of 5 passes 217/1000 tasks; 119 of those 217 passes have
  more than 10% relative conductivity error.
- Across all 1000 guesses, mean absolute conductivity error is 2.335.

Let B be the linear boundary contribution and A be the quadratic heating
coefficient interpolated at the probe on the same 31-node grid as the
verifier. Probe error is |B + A/k - Tobs|. Intersect the resulting linear
interval in 1/k with the allowed inverse-conductivity bounds and invert.
The tests check the interval against the independent finite-difference
solver, including off-grid probes. Exact floating-point boundary agreement
is not assumed.

This is a development-only, no-model diagnostic, not an RL evaluation.
The old reward and success criterion remain unchanged. The December 28
6/16 result describes probe-temperature success only; its aggregate
report cannot establish how many of those passes recovered conductivity.
Future experiments should record parameter recovery alongside probe success
and use a new held-out seed. Do not reuse this development seed as a final test.
