"""Fake score network for Score Identity Distillation (SiD).

A lightweight 4-layer version of the student trunk that learns to
approximate the true score function.  Used in the SiD inner loop
to avoid back-propagating through the teacher.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from distilcas9.models.student_agent import (
    GeomTransformerBlock,
    SingleEmbed,
    PairEmbed,
)


class FakeScoreNet(nn.Module):
    """Lightweight score network for SiD training.

    Architecture: 4 IPA layers (vs 12 in the full trunk) + score prediction head.
    Predicts the noise score (gradient of log p_t) at each residue.
    """

    def __init__(
        self,
        dim: int = 256,
        pair_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        vocab_size: int = 22,
        max_len: int = 2048,
    ) -> None:
        super().__init__()
        self.dim = dim

        # Shared embedding structure (same interface as student)
        self.single_embed = SingleEmbed(dim=dim, vocab_size=vocab_size, max_len=max_len)
        self.pair_embed = PairEmbed(pair_dim=pair_dim)

        # Lightweight trunk (4 layers instead of 12)
        self.trunk = nn.ModuleList([
            GeomTransformerBlock(dim=dim, pair_dim=pair_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])
        self.trunk_norm = nn.LayerNorm(dim)

        # Score prediction heads
        # Translation score: R^3 per residue
        self.translation_score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 3),
        )
        # Rotation score: SO(3) tangent vector per residue (axis-angle)
        self.rotation_score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 3),
        )

    def forward(
        self,
        tokens: torch.Tensor,          # (B, L)
        noise_level: torch.Tensor,      # (B, 1)
        ca_coords: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict score (gradient of log density) at given noise level.

        Returns:
            trans_score: (B, L, 3) — translation score in R^3
            rot_score:   (B, L, 3) — rotation score in SO(3) tangent space
        """
        B, L = tokens.shape

        # Embeddings
        h = self.single_embed(tokens, noise_level)
        z = self.pair_embed(L, ca_coords=ca_coords, device=tokens.device)
        if z.shape[0] == 1 and B > 1:
            z = z.expand(B, -1, -1, -1)

        # Initialize identity frames
        frames = torch.eye(4, device=tokens.device).unsqueeze(0).unsqueeze(0)
        frames = frames.expand(B, L, -1, -1).contiguous()

        # Run lightweight trunk
        for block in self.trunk:
            h, z, frames = block(h, z, frames, mask)
        h = self.trunk_norm(h)

        # Predict scores
        trans_score = self.translation_score(h)
        rot_score = self.rotation_score(h)

        return trans_score, rot_score
