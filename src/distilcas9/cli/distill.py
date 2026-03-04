"""Distill subcommand implementation.

Wired in Phase 6 (US4).
"""

from __future__ import annotations

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("cli.distill")


def run_distill(
    cfg: PipelineConfig,
    teacher_struct_path: str | None = None,
    teacher_seq_path: str | None = None,
    teacher_if_path: str | None = None,
    strategy: str = "joint",
) -> None:
    """Execute the distillation pipeline."""
    raise NotImplementedError("Distill pipeline implemented in Phase 6 (US4)")
