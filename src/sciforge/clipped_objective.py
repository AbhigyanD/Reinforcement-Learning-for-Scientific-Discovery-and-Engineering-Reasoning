"""Token-level clipped group-relative objective for future replay training."""
import math

import torch


def clipped_objective(logp, old_logp, reference_logp, advantages, mask,
                      *, epsilon=0.2, beta=0.04):
    """Return sequence-averaged loss and detached diagnostics.

    Inputs are [rollouts, tokens], except advantages [rollouts].
    Mask includes generated tokens (including EOS), never prompt or padding.
    Old and reference probabilities are fixed snapshots. KL uses the
    nonnegative sampled estimator exp(ref-current) - (ref-current) - 1.
    """
    if logp.ndim != 2 or any(
        x.shape != logp.shape for x in (old_logp, reference_logp, mask)
    ):
        raise ValueError("Expected matching two-dimensional token tensors")
    if advantages.shape != (logp.shape[0],) or mask.dtype != torch.bool:
        raise ValueError("Expected one advantage per rollout and boolean mask")
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be finite and in (0, 1)")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    counts = mask.sum(dim=1)
    if not counts.numel() or (counts == 0).any():
        raise ValueError("Every rollout must contain a generated token")
    # Select before exponentiation so padding cannot introduce NaN gradients.
    current = logp[mask]
    old = old_logp.detach()[mask]
    ref = reference_logp.detach()[mask]
    adv = advantages.detach()[:, None].expand_as(logp)[mask]
    if not all(torch.isfinite(x).all() for x in (current, old, ref, adv)):
        raise ValueError("Active inputs must be finite")
    ratio = (current - old).exp()
    delta = ref - current
    kl = torch.expm1(delta) - delta
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1-epsilon, 1+epsilon) * adv)
    terms = -surrogate + beta * kl
    if not torch.isfinite(terms).all():
        raise ValueError("Objective overflow; reject rollout batch")
    weights = counts.reciprocal()[:, None].expand_as(logp)[mask] / logp.shape[0]
    loss = (terms * weights).sum()
    return loss, {
        "sampled_kl": (kl * weights).sum().detach(),
        "clip_fraction": (((ratio - 1).abs() > epsilon) * weights).sum().detach(),
    }
