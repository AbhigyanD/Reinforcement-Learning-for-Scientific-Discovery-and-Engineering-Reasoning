# Group-relative policy gradient baseline

Run with the optional PyTorch dependency:

    python -m sciforge.grpo --steps 10 --group-size 8
    pytest -q tests/test_grpo.py

Sample multiple completions for the same scientific prompt, score each using
the existing physics verifier, normalize rewards within the group, and
optimize the mean completion-token log probability weighted by detached
advantages. Invalid or unterminated answers receive zero reward.

This is an on-policy GRPO-inspired baseline, not full GRPO: there is no
importance-ratio clipping, reference-policy KL penalty, or rollout reuse.
The model starts randomly initialized, so all-zero reward groups may dominate
and produce no useful policy gradient. Training reward is not held-out accuracy.

Next: initialize from a saved supervised checkpoint, add held-out evaluation,
then implement clipped importance ratios and reference KL with matched budgets.
No performance improvement is claimed.
