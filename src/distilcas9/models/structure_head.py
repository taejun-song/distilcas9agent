"""Structure head: SE(3)-equivariant frame prediction for backbone generation.

Takes trunk single representations + frames and outputs refined
backbone coordinates (N, CA, C, O) per residue.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class StructureHead(nn.Module):
    """Predict backbone atom coordinates from trunk representations and frames.

    Outputs (B, L, 4, 3) coordinates for N, CA, C, O atoms by predicting
    local offsets relative to each residue's SE(3) frame.
    """

    # Ideal backbone geometry offsets (Angstroms) in local frame
    # N, CA, C, O relative to CA at origin
    IDEAL_OFFSETS = [
        [-1.458, 0.0, 0.0],     # N
        [0.0, 0.0, 0.0],        # CA (origin)
        [1.525, 0.0, 0.0],      # C
        [2.401, 1.052, 0.0],    # O
    ]

    def __init__(self, dim: int = 256, num_atoms: int = 4) -> None:
        super().__init__()
        self.num_atoms = num_atoms

        # Predict per-atom offsets in local frame
        self.offset_predictor = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, num_atoms * 3),
        )

        # Predict frame refinement (small delta rotation + translation)
        self.frame_refine = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 6),  # 3 rot (axis-angle) + 3 trans
        )

        # Register ideal offsets
        self.register_buffer(
            "ideal_offsets",
            torch.tensor(self.IDEAL_OFFSETS, dtype=torch.float32),
        )

    def _axis_angle_to_rotation(self, axis_angle: torch.Tensor) -> torch.Tensor:
        """Convert axis-angle (B, L, 3) to rotation matrix (B, L, 3, 3).

        Uses Rodrigues' formula for small-angle approximation.
        """
        theta = torch.norm(axis_angle, dim=-1, keepdim=True).clamp(min=1e-8)
        k = axis_angle / theta  # unit axis

        K = torch.zeros(*k.shape[:-1], 3, 3, device=k.device)
        K[..., 0, 1] = -k[..., 2]
        K[..., 0, 2] = k[..., 1]
        K[..., 1, 0] = k[..., 2]
        K[..., 1, 2] = -k[..., 0]
        K[..., 2, 0] = -k[..., 1]
        K[..., 2, 1] = k[..., 0]

        eye = torch.eye(3, device=k.device).expand_as(K)
        sin_t = torch.sin(theta).unsqueeze(-1)
        cos_t = torch.cos(theta).unsqueeze(-1)
        R = eye + sin_t * K + (1 - cos_t) * (K @ K)
        return R

    def forward(
        self,
        h: torch.Tensor,       # (B, L, dim) — trunk single representations
        frames: torch.Tensor,  # (B, L, 4, 4) — SE(3) frames from trunk
    ) -> torch.Tensor:
        """Predict backbone coordinates.

        Returns (B, L, 4, 3) — N, CA, C, O atom positions.
        """
        B, L, _ = h.shape

        # Predict local offsets
        offsets = self.offset_predictor(h).view(B, L, self.num_atoms, 3)
        # Add ideal geometry as bias
        local_coords = self.ideal_offsets.unsqueeze(0).unsqueeze(0) + offsets

        # Refine frames
        delta = self.frame_refine(h)  # (B, L, 6)
        delta_rot = delta[:, :, :3]   # axis-angle
        delta_trans = delta[:, :, 3:]  # translation

        # Apply frame refinement
        rot = frames[:, :, :3, :3]    # (B, L, 3, 3)
        trans = frames[:, :, :3, 3]   # (B, L, 3)

        delta_R = self._axis_angle_to_rotation(delta_rot)
        refined_rot = delta_R @ rot
        refined_trans = trans + delta_trans

        # Transform local coords to global frame
        # global = R @ local + t
        global_coords = torch.einsum("blrc,blac->blar", refined_rot, local_coords)
        global_coords = global_coords + refined_trans.unsqueeze(2)

        return global_coords
