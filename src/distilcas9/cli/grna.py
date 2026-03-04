"""gRNA co-design subcommand implementation.

Wired in Phase 8.
"""

from __future__ import annotations

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("cli.grna")


def run_grna(
    cfg: PipelineConfig,
    cas9_path: str = "",
    genome: str = "hg38",
    region: str | None = None,
    top_k: int = 5,
) -> None:
    """Execute the gRNA co-design pipeline."""
    raise NotImplementedError("gRNA pipeline implemented in Phase 8")
