"""Generate subcommand implementation.

Wired in Phase 3 (US1) and Phase 4 (US2).
"""

from __future__ import annotations

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("cli.generate")


def run_generate(cfg: PipelineConfig, checkpoint_path: str | None = None) -> None:
    """Execute the generation pipeline."""
    raise NotImplementedError("Generation pipeline implemented in Phase 3 (US1)")
