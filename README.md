# SciForge
### Reinforcement Learning for Scientific Discovery and Engineering Reasoning

**Status: research-engineering starter (not yet a trained scientific LLM).**

SciForge explores whether physics-verified rewards can improve an open-weight language model's ability to propose, evaluate, and revise scientific solutions.

## First reproducible research environment

The first environment is a **1D steady-state heat conduction inverse-design task**. An agent proposes thermal conductivity (k) to match an observed temperature at a probe location. A finite-difference solver provides the reference solution; a verifier rewards valid predictions, numerical accuracy and physical constraints.

This deliberately small, testable vertical slice is intended to precede multi-step tool-using LLM training. It is **not** evidence of improved LLM reasoning until controlled experiments have been run.

### Quickstart

```bash
git clone https://github.com/AbhigyanD/Reinforcement-Learning-for-Scientific-Discovery-and-Engineering-Reasoning.git
cd Reinforcement-Learning-for-Scientific-Discovery-and-Engineering-Reasoning
python -m pip install -e ".[dev]"
pytest -q
python -m sciforge.demo
python -m sciforge.generate --count 100 --output data/generated/heat_inverse.jsonl
```

Python 3.10+; core demo requires NumPy only. Generated datasets and model checkpoints should not be committed.

For a train/evaluation smoke test, generate two JSONL files with different
seeds:

```bash
python -m sciforge.generate --count 100 --seed 42 --output data/generated/train.jsonl
python -m sciforge.generate --count 20 --seed 43 --output data/generated/eval.jsonl
```

Each row contains an `id`, a public `task`, and a private
`reference_conductivity`. Pass only `task` to the solver and reserve the
reference value for offline evaluation. IDs restart in each file, so use
the split name together with the row ID in evaluation logs. Distinct
seeds give a reproducible holdout, not an out-of-distribution benchmark.

## Research hypothesis

**H1:** GRPO with executable physics-verifiable rewards improves held-out scientific task success over (a) an unadapted baseline, (b) supervised fine-tuning, and (c) GRPO using only final-answer matching.

**H0:** Physics-verifiable rewards do not improve held-out task success under matched data and compute budgets.

Plan: frozen train/validation/test splits, at least three seeds per training method, matched inference budgets, bootstrap confidence intervals, and out-of-distribution tests on unseen boundary conditions and conductivity ranges.

## Roadmap

- [x] Finite-difference physics solver and analytical cross-check
- [x] Numerical inverse-design environment and reward verifier
- [x] Dataset generator, command-line demo, unit tests and CI
- [x] Train a tiny GPT-style transformer in PyTorch for learning fundamentals
- [ ] Establish reproducible SFT baseline using an open-weight language model
- [ ] Introduce structured tool-use trajectories and sandboxed simulator calls
- [ ] Run GRPO/PPO with matched compute and clear reward ablations
- [ ] Add neural surrogate models (PINN/FNO) and calibration studies
- [ ] Add heat-equation transient and structural/mechanical tasks
- [ ] Multi-step scientific problem-solving evaluations, uncertainty and safety analysis
- [ ] Publish a reproducible research report including failures and limitations

Current development evidence: [three-seed matched-budget CPU experiment](docs/experiments/2026-12-31-matched-suite.md). No demonstrated recovery uplift; the deterministic analytical baseline remains stronger.

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) and [docs/LEARNING_PATH.md](docs/LEARNING_PATH.md).

## Repository layout

```text
src/sciforge/            # Physics solver, task generator, reward and CLI
tests/                   # Numerical and behavioral tests
docs/                    # Research protocol and learning roadmap
.github/workflows/       # Continuous integration
data/generated/          # Locally generated datasets (gitignored)
```

## Scientific task specification

For length (L), conductivity (k>0), uniform volumetric heating (q), and fixed endpoint temperatures (T(0)=T_l, T(L)=T_r):

```text
-k d²T/dx² = q
T(x) = T_l + (T_r-T_l)x/L + q*x*(L-x)/(2*k)
```

The finite-difference solver computes interior nodes without leaking the analytical answer into its numerical routine. The verifier compares the proposed conductivity against a target probe temperature calculated from a separate reference solve. Inputs outside the valid physical range receive zero reward. Inverse tasks reject a probe at either fixed-temperature boundary or a zero heat source, because neither case contains information about conductivity. Near-boundary probes or very small nonzero heating can still be poorly conditioned; the default generator uses interior probes and strictly positive heating. Malformed tasks are rejected separately from invalid agent proposals.

**Limitations:** This is a controlled toy inverse problem, not a calibrated engineering design system; it does not solve real-world fluid dynamics, discover physical laws, or currently train an LLM.

## License

MIT. See [LICENSE](LICENSE).
