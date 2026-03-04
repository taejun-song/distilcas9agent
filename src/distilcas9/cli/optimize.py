"""Optimize subcommand implementation.

Wired in Phase 5 (US3).
"""

from __future__ import annotations

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("cli.optimize")


def run_optimize(
    cfg: PipelineConfig,
    checkpoint_path: str = "",
    resume: bool = False,
) -> None:
    """Execute the RL optimization loop."""
    raise NotImplementedError("Optimize pipeline implemented in Phase 5 (US3)")
