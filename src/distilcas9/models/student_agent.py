"""Unified student agent: shared SE(3) geometric transformer trunk + task heads.

Architecture (from research.md R4):
  Input:  per-residue (seq_embed + struct_embed + noise_embed) → h_i ∈ R^256
  Pair:   PairEmbed(distance, orientation, seqpos) → z_ij ∈ R^128
  Trunk:  12× GeomTransformerBlock(IPA + FFN + PairUpdate + FrameUpdate) → ~120M params
  Heads:
    - Structure (SiD): SE(3)-equivariant frame prediction → ~15M
    - Sequence (ProGen2): causal transformer (2 layers) + linear classifier → ~10M
    - Inverse Folding (ESM-IF1): GVP + cross-attention + classifier → ~15M

Total: ~150-200M parameters.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from distilcas9.utils.logging import get_logger

logger = get_logger("models.student_agent")


# ---------------------------------------------------------------------------
# Invariant Point Attention (IPA) — core of geometric transformer
# ---------------------------------------------------------------------------


class InvariantPointAttention(nn.Module):
    """Simplified IPA from AlphaFold2 / RFdiffusion.

    Combines standard multi-head attention on single representations
    with 3D point-based attention in local frames.
    """

    def __init__(
        self,
        dim: int = 256,
        pair_dim: int = 128,
        num_heads: int = 8,
        num_query_points: int = 4,
        num_value_points: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_query_points = num_query_points
        self.num_value_points = num_value_points

        # Standard attention projections
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        # Point attention projections (3D coordinates per head)
        self.q_points = nn.Linear(dim, num_heads * num_query_points * 3)
        self.k_points = nn.Linear(dim, num_heads * num_query_points * 3)
        self.v_points = nn.Linear(dim, num_heads * num_value_points * 3)

        # Pair bias
        self.pair_bias = nn.Linear(pair_dim, num_heads, bias=False)

        # Output projection
        out_dim = dim + num_heads * num_value_points * 3 + num_heads * pair_dim
        self.out_proj = nn.Linear(out_dim, dim)

        # Learnable weight for point attention
        self.point_weight = nn.Parameter(torch.ones(num_heads) * math.log(math.exp(1.0) - 1))

    def forward(
        self,
        h: torch.Tensor,           # (B, L, dim)
        z: torch.Tensor,           # (B, L, L, pair_dim)
        frames: torch.Tensor,      # (B, L, 4, 4) — SE(3) frames
        mask: Optional[torch.Tensor] = None,  # (B, L)
    ) -> torch.Tensor:
        B, L, _ = h.shape

        # Standard attention
        q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(B, L, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(B, L, self.num_heads, self.head_dim)

        # Attention logits: (B, H, L, L)
        attn = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(self.head_dim)

        # Pair bias
        pair_b = self.pair_bias(z).permute(0, 3, 1, 2)  # (B, H, L, L)
        attn = attn + pair_b

        # Point attention (simplified — use frame translations only)
        rotations = frames[:, :, :3, :3]  # (B, L, 3, 3)
        translations = frames[:, :, :3, 3]  # (B, L, 3)

        q_pts = self.q_points(h).view(B, L, self.num_heads, self.num_query_points, 3)
        k_pts = self.k_points(h).view(B, L, self.num_heads, self.num_query_points, 3)

        # Transform points to global frame
        q_pts_global = torch.einsum("blrc,blhpc->blhpr", rotations, q_pts) + translations[:, :, None, None, :]
        k_pts_global = torch.einsum("blrc,blhpc->blhpr", rotations, k_pts) + translations[:, :, None, None, :]

        # Point distance attention
        pt_attn = -0.5 * torch.sum(
            (q_pts_global[:, :, None, :, :, :] - k_pts_global[:, None, :, :, :, :]) ** 2,
            dim=(-1, -2),
        )  # (B, L, L, H)
        w = F.softplus(self.point_weight)
        pt_attn = pt_attn * w[None, None, None, :]
        attn = attn + pt_attn.permute(0, 3, 1, 2)

        # Mask and softmax
        if mask is not None:
            mask_2d = mask[:, None, None, :].expand_as(attn)
            attn = attn.masked_fill(~mask_2d.bool(), float("-inf"))
        attn = F.softmax(attn, dim=-1)

        # Value aggregation (standard)
        out_standard = torch.einsum("bhij,bjhd->bihd", attn, v)
        out_standard = out_standard.reshape(B, L, self.dim)

        # Value aggregation (points)
        v_pts = self.v_points(h).view(B, L, self.num_heads, self.num_value_points, 3)
        v_pts_global = torch.einsum("blrc,blhpc->blhpr", rotations, v_pts) + translations[:, :, None, None, :]
        out_pts = torch.einsum("bhij,bjhpr->bihpr", attn, v_pts_global)

        # Transform back to local frame
        inv_rot = rotations.transpose(-1, -2)
        out_pts_local = torch.einsum(
            "blrc,blhpc->blhpr",
            inv_rot,
            out_pts - translations[:, :, None, None, :],
        )
        out_pts_flat = out_pts_local.reshape(B, L, self.num_heads * self.num_value_points * 3)

        # Pair value aggregation (attention-weighted pair features)
        out_pair = torch.einsum("bhij,bjp->bihp", attn, z.mean(dim=1))
        out_pair = out_pair.reshape(B, L, self.num_heads * z.shape[-1])

        # Concatenate and project
        out = torch.cat([out_standard, out_pts_flat, out_pair], dim=-1)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Geometric Transformer Block
# ---------------------------------------------------------------------------


class PairUpdate(nn.Module):
    """Update pair representations via outer product mean."""

    def __init__(self, single_dim: int = 256, pair_dim: int = 128, hidden: int = 32) -> None:
        super().__init__()
        self.proj_a = nn.Linear(single_dim, hidden)
        self.proj_b = nn.Linear(single_dim, hidden)
        self.out = nn.Linear(hidden * hidden, pair_dim)

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        a = self.proj_a(h)  # (B, L, hidden)
        b = self.proj_b(h)  # (B, L, hidden)
        outer = torch.einsum("bih,bjk->bijhk", a, b)  # (B, L, L, hidden, hidden)
        B, L, _, h1, h2 = outer.shape
        outer = outer.reshape(B, L, L, h1 * h2)
        return z + self.out(outer)


class GeomTransformerBlock(nn.Module):
    """Single geometric transformer block: IPA + FFN + PairUpdate + FrameUpdate."""

    def __init__(
        self,
        dim: int = 256,
        pair_dim: int = 128,
        ffn_mult: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ipa = InvariantPointAttention(dim=dim, pair_dim=pair_dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.pair_update = PairUpdate(single_dim=dim, pair_dim=pair_dim)
        self.pair_norm = nn.LayerNorm(pair_dim)

        # Frame update: predict delta translation and rotation
        self.frame_update = nn.Linear(dim, 6)  # 3 for translation, 3 for rotation (axis-angle)

        # Gradient checkpointing flag (set externally to trade speed for memory)
        self.use_checkpoint = False

    def _forward_impl(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        frames: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # IPA + residual
        h = h + self.ipa(self.norm1(h), z, frames, mask)
        # FFN + residual
        h = h + self.ffn(self.norm2(h))
        # Pair update
        z = self.pair_update(h, self.pair_norm(z))
        # Frame update
        delta = self.frame_update(h)  # (B, L, 6)
        dt = delta[:, :, :3]  # translation delta
        frames = frames.clone()
        frames[:, :, :3, 3] = frames[:, :, :3, 3] + dt
        return h, z, frames

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        frames: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, h, z, frames, mask, use_reentrant=False,
            )
        return self._forward_impl(h, z, frames, mask)


# ---------------------------------------------------------------------------
# Embedding layers
# ---------------------------------------------------------------------------


class SingleEmbed(nn.Module):
    """Per-residue embedding: sequence + structure + noise level."""

    def __init__(self, dim: int = 256, vocab_size: int = 22, max_len: int = 2048) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(max_len, dim)
        self.noise_embed = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        tokens: torch.Tensor,          # (B, L) int
        noise_level: torch.Tensor,      # (B, 1) float
    ) -> torch.Tensor:
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, -1)
        h = self.token_embed(tokens) + self.pos_embed(pos)
        h = h + self.noise_embed(noise_level).unsqueeze(1)
        return h


class PairEmbed(nn.Module):
    """Pair representation from relative position and distance."""

    def __init__(self, pair_dim: int = 128, max_rel_pos: int = 32) -> None:
        super().__init__()
        self.rel_pos_embed = nn.Embedding(2 * max_rel_pos + 1, pair_dim)
        self.max_rel_pos = max_rel_pos
        self.dist_proj = nn.Sequential(
            nn.Linear(1, pair_dim),
            nn.SiLU(),
            nn.Linear(pair_dim, pair_dim),
        )

    def forward(
        self,
        seq_len: int,
        ca_coords: Optional[torch.Tensor] = None,  # (B, L, 3)
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device or (ca_coords.device if ca_coords is not None else torch.device("cpu"))
        idx = torch.arange(seq_len, device=dev)
        rel = idx.unsqueeze(0) - idx.unsqueeze(1)
        rel = rel.clamp(-self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        z = self.rel_pos_embed(rel).unsqueeze(0)  # (1, L, L, pair_dim)

        if ca_coords is not None:
            dist = torch.cdist(ca_coords, ca_coords).unsqueeze(-1)  # (B, L, L, 1)
            z = z + self.dist_proj(dist)
        return z


# ---------------------------------------------------------------------------
# Student Agent — unified model
# ---------------------------------------------------------------------------

# Amino acid vocabulary (20 standard + X unknown + padding)
AA_VOCAB = "ACDEFGHIKLMNPQRSTVWYX_"


class StudentAgent(nn.Module):
    """Unified student model with shared geometric transformer trunk.

    After distillation, this model replaces the three teachers for inference.
    """

    def __init__(
        self,
        dim: int = 256,
        pair_dim: int = 128,
        num_layers: int = 12,
        num_heads: int = 8,
        vocab_size: int = 22,
        max_len: int = 2048,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.pair_dim = pair_dim

        # Embeddings
        self.single_embed = SingleEmbed(dim=dim, vocab_size=vocab_size, max_len=max_len)
        self.pair_embed = PairEmbed(pair_dim=pair_dim)

        # Shared trunk
        self.trunk = nn.ModuleList([
            GeomTransformerBlock(dim=dim, pair_dim=pair_dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])
        self.trunk_norm = nn.LayerNorm(dim)

        # Task token embeddings (prepended to select head)
        self.task_tokens = nn.Embedding(3, dim)  # 0=structure, 1=sequence, 2=inverse_folding

        # Task heads (registered as submodules so .to() / .state_dict() work)
        from distilcas9.models.structure_head import StructureHead
        from distilcas9.models.sequence_head import SequenceHead
        from distilcas9.models.inverse_folding_head import InverseFoldingHead
        from distilcas9.models.plddt_head import PLDDTHead

        self.structure_head = StructureHead(dim=dim)
        self.sequence_head = SequenceHead(dim=dim)
        self.inverse_folding_head = InverseFoldingHead(dim=dim)
        self.plddt_head = PLDDTHead(dim=dim)

        # Separate pLDDT task token (task_id=3) — kept outside task_tokens
        # Embedding(3,dim) for backward compatibility with existing checkpoints
        self.plddt_task_token = nn.Parameter(torch.zeros(1, dim))

    def _init_frames(self, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
        """Initialize identity SE(3) frames for each residue."""
        frames = torch.eye(4, device=device).unsqueeze(0).unsqueeze(0)
        return frames.expand(batch_size, seq_len, -1, -1).contiguous()

    def encode(
        self,
        tokens: torch.Tensor,
        noise_level: torch.Tensor,
        ca_coords: Optional[torch.Tensor] = None,
        task_id: int = 0,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run shared trunk and return (single_repr, pair_repr, frames)."""
        B, L = tokens.shape

        # Single embedding + task token
        h = self.single_embed(tokens, noise_level)
        if task_id == 3:
            task_emb = self.plddt_task_token.squeeze(0)  # (dim,)
        else:
            task_emb = self.task_tokens(torch.tensor(task_id, device=tokens.device))
        h = h + task_emb.unsqueeze(0).unsqueeze(0)

        # Pair embedding
        z = self.pair_embed(L, ca_coords=ca_coords, device=tokens.device)
        if z.shape[0] == 1 and B > 1:
            z = z.expand(B, -1, -1, -1)

        # Initialize frames
        frames = self._init_frames(B, L, tokens.device)

        # Run trunk
        for block in self.trunk:
            h, z, frames = block(h, z, frames, mask)
        h = self.trunk_norm(h)

        return h, z, frames

    def generate_backbones(
        self,
        batch_size: int = 256,
        seq_len: int = 1300,
        noise_level: float = 1.0,
        temperature: float = 0.8,
        device: str = "cuda:0",
        seed: Optional[int] = None,
    ) -> list[np.ndarray]:
        """Generate backbone structures (N, CA, C, O coordinates).

        Returns list of (L, 4, 3) numpy arrays.
        """
        if seed is not None:
            torch.manual_seed(seed)

        dev = torch.device(device)
        self.to(dev)
        self.eval()

        # Dummy tokens (all unknown) + noise level
        tokens = torch.full((batch_size, seq_len), 20, dtype=torch.long, device=dev)  # 'X'
        noise = torch.full((batch_size, 1), noise_level, device=dev)

        with torch.no_grad():
            h, z, frames = self.encode(tokens, noise, task_id=0)
            # Structure head predicts refined frames → backbone coords
            coords = self.structure_head(h, frames)  # (B, L, 4, 3)

        # Add temperature-scaled noise for diversity
        if temperature > 0:
            noise_scale = temperature * 0.1
            coords = coords + torch.randn_like(coords) * noise_scale

        backbones = [coords[i].cpu().numpy() for i in range(batch_size)]
        logger.info(
            "Generated %d backbone structures (L=%d, temp=%.2f)",
            batch_size, seq_len, temperature,
        )
        return backbones

    def generate_sequences(
        self,
        backbone_coords: torch.Tensor,  # (B, L, 4, 3)
        temperature: float = 0.8,
        method: str = "inverse_folding",
        noise_level: float = 0.0,
    ) -> list[str]:
        """Generate amino acid sequences for given backbone structures.

        Args:
            backbone_coords: (B, L, 4, 3) backbone atom positions.
            temperature: sampling temperature.
            method: 'inverse_folding' or 'autoregressive'.
            noise_level: trunk noise conditioning level.

        Returns:
            List of amino acid strings (length L each).
        """
        self.eval()
        B, L = backbone_coords.shape[:2]
        device = backbone_coords.device

        # Dummy tokens + noise for trunk encoding
        tokens = torch.full((B, L), 20, dtype=torch.long, device=device)  # 'X'
        noise = torch.full((B, 1), noise_level, device=device)
        ca_coords = backbone_coords[:, :, 1, :]  # CA atoms

        task_id = 2 if method == "inverse_folding" else 1
        with torch.no_grad():
            h, z, frames = self.encode(tokens, noise, ca_coords=ca_coords, task_id=task_id)

        if method == "inverse_folding":
            token_ids = self.inverse_folding_head.sample(h, backbone_coords, temperature)
        else:
            token_ids = self.sequence_head.sample(h, temperature)

        # Decode tokens to amino acid strings
        sequences = []
        for i in range(B):
            seq = "".join(
                AA_VOCAB[t] if t < len(AA_VOCAB) else "X"
                for t in token_ids[i].cpu().tolist()
            )
            sequences.append(seq)
        return sequences

    def predict_plddt(
        self,
        tokens: torch.Tensor,
        ca_coords: Optional[torch.Tensor] = None,
        noise_level: float = 0.0,
    ) -> torch.Tensor:
        """Predict per-residue pLDDT scores.

        Args:
            tokens: (B, L) amino acid token indices.
            ca_coords: optional (B, L, 3) CA atom positions for pair embedding.
            noise_level: trunk noise conditioning level.

        Returns:
            (B, L) predicted pLDDT in [0, 100].
        """
        B = tokens.shape[0]
        device = tokens.device
        noise = torch.full((B, 1), noise_level, device=device)
        h, _, _ = self.encode(tokens, noise, ca_coords=ca_coords, task_id=3)
        return self.plddt_head(h)

    def forward(
        self,
        tokens: torch.Tensor,
        noise_level: torch.Tensor,
        ca_coords: Optional[torch.Tensor] = None,
        task_id: int = 0,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass returning trunk outputs."""
        return self.encode(tokens, noise_level, ca_coords, task_id, mask)
