# Research protocol

## Objective
Test whether programmatic physics-based rewards improve tool-using scientific reasoning by an open-weight LLM. The codebase currently implements only the finite-difference task, reward, and dataset generator.

## Phase 0: trustworthy task verification
1. Compare finite-difference solutions to independent analytical solutions.
2. Audit task validity, invalid actions, and reward monotonicity.
3. Ensure training and evaluation data are generated with disjoint random seeds and documented physical parameter ranges.
4. Avoid leakage: never include held-out reference conductivity in model inputs.
5. Require successful unit tests and deterministic generation before model training.

## Phase 1: experimental baselines
- Direct prompting with a fixed open model and decoding budget.
- Supervised fine-tuning with matched training data.
- RL with final-answer-only reward.
- RL with simulator-based verification reward.
- RL with simulator feedback and iterative revisions.

## Phase 2: evaluation
Primary metric: task success under a fixed temperature-error tolerance and computation budget.
Secondary: mean absolute probe error, out-of-range proposal rate, time and tokens per solved task, OOD generalization, calibrated uncertainty.
Report bootstrap confidence intervals, seeds, training FLOP or GPU-hour budget, hyperparameters and costs.

## Data/measurement cautions
A one-point inverse heat problem can be solved analytically and may be too easy; it is a **pipeline sanity-check**, not the final research benchmark. Extend to underdetermined, noisy, multi-probe, multi-step design tasks. Preserve independent reference solvers and hold-out splits. Any observed performance improvement requires measured experiments; do not make such claims from this starter repository.

## Proposed ablations
- Remove simulator feedback.
- Remove physical validity penalty.
- Vary reward temperature error scale.
- Fix versus vary tool-call budget.
- In-distribution versus extrapolation splits.

## Safety
Run generated code only inside isolated sandboxes with time, memory and network constraints. Never execute untrusted model-generated Python directly on the host. Review physical feasibility and failure modes before describing results as engineering-relevant.
