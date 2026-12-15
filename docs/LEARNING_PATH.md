# Six-month learning and implementation pathway

| Weeks | Learn | Produce | Verify |
| --- | --- | --- | --- |
| 1–4 | PyTorch autograd, optimization, attention, Transformers | Tiny decoder-only LM | Loss decreases; test overfitting |
| 5–8 | ODE/PDE numerical methods, linear algebra | Heat finite differences and inverse tasks | Analytical agreement; boundary tests |
| 9–11 | PINNs, neural operators, calibration | Physics surrogate baseline | Held-out relative error |
| 12–15 | MDPs, policy gradients, PPO, GRPO, RLVR | Fine-tuned policy with verifier | Matched-budget learning curves |
| 16–19 | LoRA, distributed training, vLLM, evaluation | Batched rollout and training system | Reproducible runs and profiling |
| 20–24 | Hypotheses, ablations, uncertainty, paper writing | Research paper and benchmark suite | Confidence intervals and OOD tests |

Start at the smallest scale possible. A GPU is needed for substantial LLM training, but not the initial physics simulator, reward or tests. Follow experimental evidence rather than promising predetermined accuracy gains.
