# First clipped-policy continuation pilot

Run locally on CPU on 2026-12-25 (Toronto), Python 3.12, PyTorch 2.16.0+cpu,
NumPy 2.3.5. This is one small exploratory run, not evidence of a general
scientific-reasoning improvement.

## Reproduce

Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and run:

```sh
python -m sciforge.scientific_sft --count 64 --test-count 16 --steps 80 --seed 42 --checkpoint sft.pt
python -m sciforge.grpo --seed 44 --steps 8 --group-size 8 --checkpoint sft.pt --output-checkpoint onpolicy.pt
python -m sciforge.clipped_grpo --seed 44 --steps 8 --group-size 8 --epochs 2 --checkpoint sft.pt --output-checkpoint clipped.pt
python -m sciforge.compare_policies sft.pt onpolicy.pt --eval-seed 9001 --count 16
python -m sciforge.compare_policies sft.pt clipped.pt --eval-seed 9001 --count 16
```

SFT uses training seed 42 and validation seed 43. Both continuation arms
use seed 44. Evaluation uses 16 identical untouched cases (seed 9001),
greedy decoding with a 12-token limit, and probe-error tolerance 0.05.
Neither continuation arm was selected or tuned using this evaluation.

| Held-out measure | Frozen SFT | On-policy | Clipped |
|---|---:|---:|---:|
| Valid | 15/16 | 15/16 | 16/16 |
| Terminated | 16/16 | 16/16 | 16/16 |
| Success | 0/16 | 0/16 | 1/16 |
| Mean reward | 0.14051 | 0.22858 | 0.46206 |
| Mean probe error among valid | 1.46439 | 1.36295 | 0.87086 |
| Mean conductivity error among valid | 4.44115 | 4.34979 | 3.64965 |

Paired conductivity-error change versus frozen SFT on 15 jointly valid cases:
- On-policy: -0.09136.
- Clipped: -0.84514.

Both continuation arms sampled 64 rollouts (8 groups of 8); each had
53 valid rollouts, 63 terminated rollouts, and 8 nonconstant-reward groups.
The on-policy arm took 8 optimizer steps and the clipped arm took 16.
The extra updates are a confound: this is a matched-rollout-budget comparison,
not a matched-compute or optimizer-step comparison. Repeated seeds, larger
held-out sets, and an optimizer-step-matched ablation are necessary before
drawing any conclusion about the benefit of clipping, KL, or rollout reuse.
