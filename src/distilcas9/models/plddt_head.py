"""pLDDT prediction head: per-residue confidence estimation.

Predicts per-residue pLDDT scores (0-100 scale) from trunk single
representations.  Used for fast proxy structural evaluation in the
RL loop, replacing expensive ESMFold oracle calls.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PLDDTHead(nn.Module):
    """Predict per-residue pLDDT from trunk representations.

    Architecture:
        LayerNorm → Linear → GELU → Linear → GELU → Linear → sigmoid × 100

    Output shape: (B, L) with values in [0, 100].
    ~264K parameters with default settings.
    """

    def __init__(self, dim: int = 256, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Predict pLDDT scores.

        Args:
            h: (B, L, dim) trunk single representations.

        Returns:
            (B, L) predicted pLDDT scores in [0, 100].
        """
        raw = self.net(h).squeeze(-1)  # (B, L)
        return torch.sigmoid(raw) * 100.0
