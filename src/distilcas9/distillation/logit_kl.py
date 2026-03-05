"""KL logit distillation for sequence and inverse folding heads.

Temperature-scaled KL divergence from teacher logits to student logits.
Supports both ProGen2 (sequence) and ESM-IF1 (inverse folding) teachers.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from distilcas9.utils.config import LogitKLConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("distillation.logit_kl")


def kl_divergence_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
    length_normalize: bool = True,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute temperature-scaled KL divergence between logit distributions.

    KL(teacher || student) = sum_i p_teacher_i * log(p_teacher_i / p_student_i)

    Using softmax at temperature T:
      p = softmax(logits / T)

    The gradient magnitude is scaled by T^2 to compensate for temperature
    scaling in the softmax.

    Args:
        student_logits: (B, L, V) student output logits.
        teacher_logits: (B, L, V) teacher output logits.
        temperature: softmax temperature (higher → softer distributions).
        length_normalize: divide loss by sequence length.
        mask: (B, L) optional mask for valid positions.

    Returns:
        Scalar KL divergence loss.
    """
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)

    # KL = sum p_teacher * (log p_teacher - log p_student)
    kl = F.kl_div(log_p_student, p_teacher, reduction="none").sum(dim=-1)  # (B, L)

    if mask is not None:
        kl = kl * mask
        seq_lengths = mask.sum(dim=-1).clamp(min=1)
    else:
        seq_lengths = torch.tensor(kl.shape[1], dtype=kl.dtype, device=kl.device)

    # Scale by T^2 (standard knowledge distillation scaling)
    kl = kl * (temperature ** 2)

    if length_normalize:
        kl = kl.sum(dim=-1) / seq_lengths
    else:
        kl = kl.sum(dim=-1)

    return kl.mean()


class SequenceDistiller:
    """KL logit distillation from ProGen2 teacher to student sequence head.

    The teacher provides soft logits over the amino acid vocabulary;
    the student sequence head learns to match these via KL divergence.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: Optional[nn.Module] = None,
        config: LogitKLConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.cfg = config or LogitKLConfig()
        self.device = torch.device(device)
        self.student.to(self.device)

        if self.teacher is not None:
            self.teacher.to(self.device)
            self.teacher.eval()

        self.optimizer = torch.optim.AdamW(
            self.student.parameters(), lr=self.cfg.learning_rate,
        )
        self.history: list[dict] = []

    def _get_teacher_logits(
        self,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Get teacher logits for a batch of token sequences.

        If no teacher is loaded, generates synthetic soft targets
        (one-hot + uniform smoothing) for standalone testing.
        """
        if self.teacher is not None:
            with torch.no_grad():
                out = self.teacher(tokens)
                if isinstance(out, tuple):
                    return out[0]
                if hasattr(out, "logits"):
                    return out.logits
                return out

        # Synthetic teacher: smoothed one-hot (for testing without teacher)
        B, L = tokens.shape
        V = 22  # amino acid vocab size
        logits = torch.zeros(B, L, V, device=self.device)
        logits.scatter_(2, tokens.unsqueeze(-1).clamp(0, V - 1), 5.0)
        logits += torch.randn_like(logits) * 0.5
        return logits

    def _get_student_logits(
        self,
        tokens: torch.Tensor,
        backbone_coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get student sequence head logits."""
        B, L = tokens.shape
        noise = torch.zeros(B, 1, device=self.device)
        ca_coords = backbone_coords[:, :, 1, :] if backbone_coords is not None else None

        h, z, frames = self.student.encode(
            tokens, noise, ca_coords=ca_coords, task_id=1,
        )
        # Sequence head forward (get logits, not samples)
        logits = self.student.sequence_head(h)  # (B, L, V)
        return logits

    def train_step(
        self,
        tokens: torch.Tensor,
        backbone_coords: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Single training step for sequence head KL distillation.

        Args:
            tokens: (B, L) input token sequences.
            backbone_coords: (B, L, 4, 3) optional backbone coordinates.
            mask: (B, L) optional valid position mask.

        Returns:
            Dict with loss values.
        """
        self.student.train()

        teacher_logits = self._get_teacher_logits(tokens)
        student_logits = self._get_student_logits(tokens, backbone_coords)

        # Ensure matching vocab dimensions
        V_s = student_logits.shape[-1]
        V_t = teacher_logits.shape[-1]
        if V_s != V_t:
            min_v = min(V_s, V_t)
            student_logits = student_logits[..., :min_v]
            teacher_logits = teacher_logits[..., :min_v]

        loss = kl_divergence_logits(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            temperature=self.cfg.temperature,
            length_normalize=self.cfg.length_normalize,
            mask=mask,
        )

        total_loss = self.cfg.kl_weight * loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.optimizer.step()

        return {"kl_loss": loss.item(), "total_loss": total_loss.item()}

    def distill(
        self,
        data_iter,
        total_steps: int = 10000,
        log_every: int = 100,
    ) -> list[dict]:
        """Run KL distillation loop for sequence head.

        Args:
            data_iter: iterator yielding (tokens, backbone_coords, mask) tuples.
            total_steps: number of training steps.
            log_every: logging interval.

        Returns:
            Training history.
        """
        logger.info("Sequence KL distillation: %d steps, T=%.1f", total_steps, self.cfg.temperature)
        self.history = []

        for step in range(total_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                # Synthetic data fallback
                tokens = torch.randint(0, 20, (4, 128), device=self.device)
                batch = (tokens, None, None)

            tokens = batch[0].to(self.device)
            coords = batch[1].to(self.device) if len(batch) > 1 and batch[1] is not None else None
            mask = batch[2].to(self.device) if len(batch) > 2 and batch[2] is not None else None

            metrics = self.train_step(tokens, coords, mask)
            metrics["step"] = step
            self.history.append(metrics)

            if (step + 1) % log_every == 0:
                logger.info(
                    "Seq KL step %d/%d: kl=%.5f total=%.5f",
                    step + 1, total_steps,
                    metrics["kl_loss"], metrics["total_loss"],
                )

        logger.info("Sequence KL distillation complete")
        return self.history


class InverseFoldingDistiller:
    """KL logit distillation from ESM-IF1 teacher to student inverse folding head.

    Structure-conditioned distillation: the teacher takes backbone
    coordinates as input and outputs logits over the amino acid vocabulary.
    The student inverse folding head learns to match.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: Optional[nn.Module] = None,
        config: LogitKLConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.cfg = config or LogitKLConfig()
        self.device = torch.device(device)
        self.student.to(self.device)

        if self.teacher is not None:
            self.teacher.to(self.device)
            self.teacher.eval()

        self.optimizer = torch.optim.AdamW(
            self.student.parameters(), lr=self.cfg.learning_rate,
        )
        self.history: list[dict] = []

    def _get_teacher_logits(
        self,
        backbone_coords: torch.Tensor,
        tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Get teacher logits conditioned on backbone structure.

        For ESM-IF1, the input is backbone coordinates.
        """
        if self.teacher is not None:
            with torch.no_grad():
                out = self.teacher(backbone_coords)
                if isinstance(out, tuple):
                    return out[0]
                if hasattr(out, "logits"):
                    return out.logits
                return out

        # Synthetic teacher for standalone testing
        B, L = backbone_coords.shape[:2]
        V = 22
        logits = torch.randn(B, L, V, device=self.device)
        if tokens is not None:
            logits.scatter_(2, tokens.unsqueeze(-1).clamp(0, V - 1), 5.0)
        return logits

    def _get_student_logits(
        self,
        tokens: torch.Tensor,
        backbone_coords: torch.Tensor,
    ) -> torch.Tensor:
        """Get student inverse folding head logits."""
        B, L = tokens.shape
        noise = torch.zeros(B, 1, device=self.device)
        ca_coords = backbone_coords[:, :, 1, :]

        h, z, frames = self.student.encode(
            tokens, noise, ca_coords=ca_coords, task_id=2,
        )
        logits = self.student.inverse_folding_head(h, backbone_coords)
        return logits

    def train_step(
        self,
        tokens: torch.Tensor,
        backbone_coords: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Single training step for inverse folding KL distillation."""
        self.student.train()

        teacher_logits = self._get_teacher_logits(backbone_coords, tokens)
        student_logits = self._get_student_logits(tokens, backbone_coords)

        V_s = student_logits.shape[-1]
        V_t = teacher_logits.shape[-1]
        if V_s != V_t:
            min_v = min(V_s, V_t)
            student_logits = student_logits[..., :min_v]
            teacher_logits = teacher_logits[..., :min_v]

        loss = kl_divergence_logits(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            temperature=self.cfg.temperature,
            length_normalize=self.cfg.length_normalize,
            mask=mask,
        )

        total_loss = self.cfg.kl_weight * loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.optimizer.step()

        return {"kl_loss": loss.item(), "total_loss": total_loss.item()}

    def distill(
        self,
        data_iter,
        total_steps: int = 10000,
        log_every: int = 100,
    ) -> list[dict]:
        """Run KL distillation loop for inverse folding head.

        Args:
            data_iter: iterator yielding (tokens, backbone_coords, mask) tuples.
            total_steps: number of training steps.
            log_every: logging interval.

        Returns:
            Training history.
        """
        logger.info(
            "Inverse folding KL distillation: %d steps, T=%.1f",
            total_steps, self.cfg.temperature,
        )
        self.history = []

        for step in range(total_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                tokens = torch.randint(0, 20, (4, 128), device=self.device)
                coords = torch.randn(4, 128, 4, 3, device=self.device)
                batch = (tokens, coords, None)

            tokens = batch[0].to(self.device)
            coords = batch[1].to(self.device)
            mask = batch[2].to(self.device) if len(batch) > 2 and batch[2] is not None else None

            metrics = self.train_step(tokens, coords, mask)
            metrics["step"] = step
            self.history.append(metrics)

            if (step + 1) % log_every == 0:
                logger.info(
                    "IF KL step %d/%d: kl=%.5f total=%.5f",
                    step + 1, total_steps,
                    metrics["kl_loss"], metrics["total_loss"],
                )

        logger.info("Inverse folding KL distillation complete")
        return self.history
