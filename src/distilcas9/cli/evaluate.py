"""Evaluate subcommand implementation.

Wired in Phase 7 (US5).
"""

from __future__ import annotations

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("cli.evaluate")


def run_evaluate(
    cfg: PipelineConfig,
    sequences_path: str = "",
    oracle_names: list[str] | None = None,
) -> None:
    """Execute the evaluation pipeline."""
    raise NotImplementedError("Evaluate pipeline implemented in Phase 7 (US5)")
