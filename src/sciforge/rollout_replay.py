"""Store behavior-policy completions and replay their token probabilities."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class Completion:
    prompt_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    old_log_probs: tuple[float, ...]
    terminated: bool

    def __post_init__(self):
        if not self.prompt_ids or not self.token_ids:
            raise ValueError("Prompt and completion must be nonempty")
        if len(self.token_ids) != len(self.old_log_probs):
            raise ValueError("Store exactly one behavior log probability per generated token")


def _require_eval(model):
    if model.training:
        raise ValueError("Use model.eval() to disable dropout during sampling and replay")


@torch.no_grad()
def sample_completion(model, prompt_ids, *, max_tokens: int, eos_id: int) -> Completion:
    """Draw from the unmodified policy, retaining EOS and detached behavior scores."""
    _require_eval(model)
    prefix = tuple(prompt_ids)
    if not prefix or len(prefix) > model.config.context_length or max_tokens < 1:
        raise ValueError("Need a nonempty prompt within context and a positive token budget")
    if not 0 <= eos_id < model.config.vocab_size:
        raise ValueError("EOS must be in the vocabulary")
    device = next(model.parameters()).device
    ids = torch.tensor([prefix], device=device)
    tokens, logs = [], []
    budget = min(max_tokens, model.config.context_length - len(prefix) + 1)
    for _ in range(budget):
        logits, _ = model(ids)
        distribution = torch.distributions.Categorical(logits=logits[0, -1])
        token = distribution.sample()
        tokens.append(int(token))
        logs.append(float(distribution.log_prob(token)))
        if tokens[-1] == eos_id:
            break
        ids = torch.cat((ids, token.reshape(1, 1)), dim=1)
    return Completion(prefix, tuple(tokens), tuple(logs), tokens[-1] == eos_id)


def replay_log_probs(model, completions: list[Completion]):
    """Teacher-force stored tokens, preserving gradients only for the current policy.

    Returns [rollouts, max_completion_length] log probabilities and a boolean mask.
    Padding is on the right; entries for prompt tokens are never returned.
    """
    _require_eval(model)
    if not completions:
        raise ValueError("At least one completion is required")
    device = next(model.parameters()).device
    vectors = []
    for sample in completions:
        ids = torch.tensor([sample.prompt_ids + sample.token_ids], device=device)
        if ids.size(1) - 1 > model.config.context_length:
            raise ValueError("Replay exceeds model context")
        logits, _ = model(ids[:, :-1])
        start = len(sample.prompt_ids) - 1
        token_logits = logits[0, start:]
        targets = ids[0, start + 1:].unsqueeze(-1)
        vectors.append(F.log_softmax(token_logits, dim=-1).gather(-1, targets).squeeze(-1))
    scores = pad_sequence(vectors, batch_first=True)
    lengths = torch.tensor([len(s.token_ids) for s in completions], device=device)
    mask = torch.arange(scores.size(1), device=device)[None, :] < lengths[:, None]
    return scores, mask


def behavior_log_probs(completions: list[Completion], like: torch.Tensor) -> torch.Tensor:
    """Rebuild the fixed behavior-policy matrix on the current policy device/dtype."""
    if not completions:
        raise ValueError("At least one completion is required")
    result = pad_sequence(
        [like.new_tensor(sample.old_log_probs) for sample in completions],
        batch_first=True,
    )
    if result.shape != like.shape:
        raise ValueError("Behavior and current log probability shapes must match")
    return result
