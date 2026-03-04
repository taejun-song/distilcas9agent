"""Sequence head: causal transformer for autoregressive amino acid generation.

Architecture: 2 causal transformer layers + linear classifier over 22-token
vocabulary (20 standard AAs + X + padding).  Distilled from ProGen2.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal (masked) self-attention."""

    def __init__(self, dim: int = 256, num_heads: int = 8, max_len: int = 2048) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_len, max_len)).unsqueeze(0).unsqueeze(0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(self.causal_mask[:, :, :L, :L] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, L, -1)
        return self.out(out)


class SequenceHead(nn.Module):
    """Autoregressive amino acid sequence generator.

    Takes trunk single representations and generates tokens left-to-right.
    """

    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        vocab_size: int = 22,
        max_len: int = 2048,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size

        # Projection from trunk dim to sequence head dim
        self.input_proj = nn.Linear(dim, dim)

        # Causal transformer layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "attn_norm": nn.LayerNorm(dim),
                "attn": CausalSelfAttention(dim=dim, num_heads=num_heads, max_len=max_len),
                "ffn_norm": nn.LayerNorm(dim),
                "ffn": nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.GELU(),
                    nn.Linear(dim * 4, dim),
                ),
            }))

        self.final_norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, vocab_size)

    def forward(
        self,
        h: torch.Tensor,  # (B, L, dim) — trunk representations
    ) -> torch.Tensor:
        """Compute logits for each position.

        Returns (B, L, vocab_size) logits.
        """
        x = self.input_proj(h)

        for layer in self.layers:
            x = x + layer["attn"](layer["attn_norm"](x))
            x = x + layer["ffn"](layer["ffn_norm"](x))

        x = self.final_norm(x)
        return self.classifier(x)

    def sample(
        self,
        h: torch.Tensor,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        """Sample amino acid tokens from the logit distribution.

        Returns (B, L) integer tokens.
        """
        logits = self.forward(h)  # (B, L, vocab)
        logits = logits / max(temperature, 1e-8)

        # Nucleus (top-p) sampling
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        mask = cumprobs - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[mask] = float("-inf")
        # Unsort
        logits = sorted_logits.scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        tokens = torch.multinomial(probs.view(-1, self.vocab_size), 1)
        return tokens.view(h.shape[0], h.shape[1])
