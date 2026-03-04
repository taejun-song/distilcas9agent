"""Inverse folding head: structure-conditioned sequence design.

Architecture: GVP feature extractor + cross-attention to trunk +
linear classifier.  Distilled from ESM-IF1.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GVPFeatureExtractor(nn.Module):
    """Geometric Vector Perceptron feature extractor.

    Converts backbone coordinates into scalar + vector features
    that capture local geometric context.
    """

    def __init__(self, scalar_dim: int = 128, vector_dim: int = 64) -> None:
        super().__init__()
        self.scalar_dim = scalar_dim
        self.vector_dim = vector_dim

        # Input: 4 backbone atoms × 3 coords = 12 scalar features + 4 vectors
        self.scalar_proj = nn.Sequential(
            nn.Linear(12, scalar_dim),
            nn.GELU(),
            nn.Linear(scalar_dim, scalar_dim),
        )

        # Edge features from pairwise distances and orientations
        self.edge_proj = nn.Sequential(
            nn.Linear(16, scalar_dim),  # 4 atoms × 4 distance features
            nn.GELU(),
            nn.Linear(scalar_dim, scalar_dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Extract geometric features from backbone coordinates.

        Args:
            coords: (B, L, 4, 3) backbone atom positions (N, CA, C, O)

        Returns:
            (B, L, scalar_dim) geometric features
        """
        B, L, _, _ = coords.shape

        # Flatten per-residue atom coords as scalar features
        flat = coords.reshape(B, L, 12)
        node_feat = self.scalar_proj(flat)

        # Local geometry: distances between consecutive residues
        if L > 1:
            # CA-CA distances for sequential residues
            ca = coords[:, :, 1, :]  # (B, L, 3)
            diffs = ca[:, 1:, :] - ca[:, :-1, :]  # (B, L-1, 3)
            dists = torch.norm(diffs, dim=-1, keepdim=True)  # (B, L-1, 1)

            # Pad to match sequence length
            pad = torch.zeros(B, 1, 1, device=coords.device)
            dists_padded = torch.cat([pad, dists], dim=1)  # (B, L, 1)

            # Combine with node features
            node_feat = node_feat + F.pad(
                self.edge_proj(
                    torch.cat([dists_padded.expand(-1, -1, 16)], dim=-1)
                ),
                (0, 0),
            )

        return node_feat


class InverseFoldingHead(nn.Module):
    """Structure-conditioned sequence design head.

    Uses GVP features from backbone coordinates + cross-attention to
    trunk representations to predict amino acid sequence.
    """

    def __init__(
        self,
        dim: int = 256,
        gvp_dim: int = 128,
        num_heads: int = 8,
        vocab_size: int = 22,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size

        # GVP feature extraction
        self.gvp = GVPFeatureExtractor(scalar_dim=gvp_dim)

        # Project GVP features to trunk dim
        self.gvp_proj = nn.Linear(gvp_dim, dim)

        # Cross-attention: GVP features attend to trunk representations
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.cross_norm_q = nn.LayerNorm(dim)
        self.cross_norm_kv = nn.LayerNorm(dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

        # Output classifier
        self.output_norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, vocab_size)

    def forward(
        self,
        h: torch.Tensor,        # (B, L, dim) — trunk single representations
        coords: torch.Tensor,   # (B, L, 4, 3) — backbone coordinates
    ) -> torch.Tensor:
        """Predict sequence logits conditioned on structure.

        Returns (B, L, vocab_size) logits.
        """
        # Extract geometric features
        geom = self.gvp(coords)           # (B, L, gvp_dim)
        geom = self.gvp_proj(geom)        # (B, L, dim)

        # Cross-attention: geometric features query trunk representations
        q = self.cross_norm_q(geom)
        kv = self.cross_norm_kv(h)
        attended, _ = self.cross_attn(q, kv, kv)
        x = geom + attended

        # FFN
        x = x + self.ffn(x)

        # Classify
        x = self.output_norm(x)
        return self.classifier(x)

    def sample(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        """Sample amino acid tokens from structure-conditioned logits.

        Returns (B, L) integer tokens.
        """
        logits = self.forward(h, coords) / max(temperature, 1e-8)
        probs = F.softmax(logits, dim=-1)
        tokens = torch.multinomial(
            probs.view(-1, self.vocab_size), 1
        ).view(h.shape[0], h.shape[1])
        return tokens
