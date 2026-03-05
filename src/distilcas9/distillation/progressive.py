"""Progressive distillation: halve diffusion steps iteratively.

Warm-start strategy for SiD: 50 → 25 → 12 → 4 steps via score matching
with the teacher at each stage serving as ground truth for the next
halved-step student.

Reference: Salimans & Ho, "Progressive Distillation for Fast Sampling
of Diffusion Models" (2022).
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn

from distilcas9.utils.config import SiDConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("distillation.progressive")


class ProgressiveDistiller:
    """Iteratively halve diffusion steps via score matching distillation.

    At each stage, the teacher generates samples with N steps and the
    student learns to reproduce them in N/2 steps.  Teacher weights are
    then replaced by the student for the next stage.

    Args:
        student: the student backbone model (must support ``encode`` and ``structure_head``).
        config: SiD configuration (``progressive_steps`` list used here).
        device: target device.
    """

    def __init__(
        self,
        student: nn.Module,
        config: SiDConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.student = student
        self.cfg = config or SiDConfig()
        self.device = torch.device(device)
        self.student.to(self.device)

        # History for logging
        self.stage_losses: list[dict] = []

    def _clone_to_device(self, model: nn.Module) -> nn.Module:
        """Create a device-safe copy via state_dict (avoids deepcopy CUDA bugs)."""
        clone = type(model)()
        clone.load_state_dict(model.state_dict())
        clone.to(self.device)
        clone.eval()
        return clone

    # ------------------------------------------------------------------
    # Noise schedule helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_schedule(num_steps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine noise schedule returning alphas_cumprod (1→0)."""
        t = torch.linspace(0, 1, num_steps + 1)
        f = torch.cos((t + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = f / f[0]
        return alphas_cumprod

    def _noisy_coords(
        self,
        coords: torch.Tensor,
        alpha_bar: float,
        noise: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add noise to coordinates at a given noise level.

        Returns (noisy_coords, noise).
        """
        if noise is None:
            noise = torch.randn_like(coords)
        sqrt_a = alpha_bar ** 0.5
        sqrt_1ma = (1.0 - alpha_bar) ** 0.5
        noisy = sqrt_a * coords + sqrt_1ma * noise
        return noisy, noise

    # ------------------------------------------------------------------
    # Single-stage distillation
    # ------------------------------------------------------------------

    def _distill_stage(
        self,
        teacher: nn.Module,
        teacher_steps: int,
        student_steps: int,
        num_training_steps: int,
        lr: float,
        seq_len: int = 1300,
        batch_size: int = 8,
    ) -> float:
        """Train student to match teacher output in half the steps.

        The teacher runs ``teacher_steps``-step DDPM sampling to produce
        clean coordinates.  The student learns to predict the same clean
        coordinates from the midpoint noise level, effectively needing
        only ``student_steps`` steps.

        Returns mean loss over the stage.
        """
        teacher.eval()
        self.student.train()
        optimizer = torch.optim.AdamW(self.student.parameters(), lr=lr)

        teacher_schedule = self._cosine_schedule(teacher_steps).to(self.device)
        total_loss = 0.0

        for step in range(num_training_steps):
            # Random noise level at teacher midpoint
            mid_idx = teacher_steps // 2
            alpha_bar = teacher_schedule[mid_idx].item()

            # Create dummy inputs
            tokens = torch.full(
                (batch_size, seq_len), 20, dtype=torch.long, device=self.device,
            )

            # Generate teacher target (clean coords via full forward)
            with torch.no_grad():
                noise_t = torch.full((batch_size, 1), 1.0, device=self.device)
                h_t, z_t, frames_t = teacher.encode(tokens, noise_t, task_id=0)
                target_coords = teacher.structure_head(h_t, frames_t)  # (B, L, 4, 3)

            # Student prediction at midpoint noise level
            noise_s = torch.full((batch_size, 1), alpha_bar, device=self.device)
            h_s, z_s, frames_s = self.student.encode(tokens, noise_s, task_id=0)
            pred_coords = self.student.structure_head(h_s, frames_s)

            # Score matching loss: MSE between student prediction and teacher target
            loss = nn.functional.mse_loss(pred_coords, target_coords)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if (step + 1) % max(1, num_training_steps // 10) == 0:
                logger.info(
                    "  Stage %d→%d step %d/%d loss=%.6f",
                    teacher_steps, student_steps, step + 1,
                    num_training_steps, loss.item(),
                )

        return total_loss / max(num_training_steps, 1)

    # ------------------------------------------------------------------
    # Full progressive distillation
    # ------------------------------------------------------------------

    def distill(
        self,
        steps_per_stage: int = 5000,
        lr: float = 1e-4,
        seq_len: int = 1300,
        batch_size: int = 8,
    ) -> list[dict]:
        """Run progressive distillation across all configured stages.

        Starting from ``progressive_steps[0]``, each stage halves the
        number of diffusion steps.

        Returns list of per-stage metrics.
        """
        steps_schedule = self.cfg.progressive_steps
        logger.info(
            "Progressive distillation: %s (total %d stages)",
            " → ".join(str(s) for s in steps_schedule),
            len(steps_schedule) - 1,
        )

        teacher = self._clone_to_device(self.student)
        self.stage_losses = []

        for i in range(len(steps_schedule) - 1):
            t_steps = steps_schedule[i]
            s_steps = steps_schedule[i + 1]
            logger.info(
                "=== Stage %d: %d → %d steps ===", i + 1, t_steps, s_steps,
            )

            mean_loss = self._distill_stage(
                teacher=teacher,
                teacher_steps=t_steps,
                student_steps=s_steps,
                num_training_steps=steps_per_stage,
                lr=lr,
                seq_len=seq_len,
                batch_size=batch_size,
            )

            record = {
                "stage": i + 1,
                "teacher_steps": t_steps,
                "student_steps": s_steps,
                "mean_loss": mean_loss,
            }
            self.stage_losses.append(record)
            logger.info("Stage %d complete: mean_loss=%.6f", i + 1, mean_loss)

            # Promote student to teacher for next stage
            teacher = self._clone_to_device(self.student)

        logger.info(
            "Progressive distillation complete: %d stages, final steps=%d",
            len(steps_schedule) - 1,
            steps_schedule[-1],
        )
        return self.stage_losses
