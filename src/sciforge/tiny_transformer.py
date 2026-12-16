"""Educational decoder-only transformer, not a production or RL-trained LLM."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int
    context_length: int = 64
    n_embd: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.0

    def validate(self) -> None:
        dims = (self.vocab_size, self.context_length, self.n_embd,
                self.n_heads, self.n_layers)
        if min(dims) <= 0:
            raise ValueError("Architecture dimensions must be positive")
        if self.n_embd % self.n_heads:
            raise ValueError("n_embd must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention using an explicit causal mask."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.n_embd // config.n_heads
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length,
                                  dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=-1)
        q = q.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~self.causal_mask[:length, :length],
                                    torch.finfo(scores.dtype).min)
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        result = (weights @ v).transpose(1, 2).contiguous().view(batch, length, channels)
        return self.resid_dropout(self.proj(result))


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class TinyTransformer(nn.Module):
    """Token/position embeddings, causal attention blocks and language-model logits."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.n_embd)
        self.positions = nn.Embedding(config.context_length, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *(TransformerBlock(config) for _ in range(config.n_layers))
        )
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        batch, length = input_ids.shape
        if length < 1 or length > self.config.context_length:
            raise ValueError("sequence length must be in [1, context_length]")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("targets shape must match input_ids")
        pos = torch.arange(length, device=input_ids.device)
        x = self.dropout(self.tokens(input_ids) + self.positions(pos)[None, :, :])
        logits = self.head(self.final_norm(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(batch * length, -1), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, new_tokens: int,
                 temperature: float = 1.0) -> torch.Tensor:
        if new_tokens < 0 or temperature <= 0:
            raise ValueError("new_tokens must be nonnegative and temperature positive")
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must contain at least one token per batch")
        was_training = self.training
        self.eval()
        try:
            for _ in range(new_tokens):
                logits, _ = self(input_ids[:, -self.config.context_length:])
                probabilities = F.softmax(logits[:, -1, :] / temperature, dim=-1)
                next_id = torch.multinomial(probabilities, num_samples=1)
                input_ids = torch.cat((input_ids, next_id), dim=1)
        finally:
            self.train(was_training)
        return input_ids
