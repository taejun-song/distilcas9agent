"""Structured logging for reproducibility (FR-015).

Provides JSON-formatted logging of generation runs, oracle evaluations,
and RL loop iterations.  Every log record includes a timestamp, git hash
(when available), and random seed for full reproducibility.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_hash() -> str:
    """Return short git commit hash or 'unknown'."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


_CACHED_GIT_HASH: str | None = None


def git_hash() -> str:
    """Cached git hash lookup."""
    global _CACHED_GIT_HASH
    if _CACHED_GIT_HASH is None:
        _CACHED_GIT_HASH = _git_hash()
    return _CACHED_GIT_HASH


# ---------------------------------------------------------------------------
# Structured log records
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    """Metadata for a single pipeline run."""

    run_id: str
    command: str
    config: dict[str, Any]
    seed: int
    git_hash: str
    started_at: str
    finished_at: str | None = None
    status: str = "running"

    def finish(self, status: str = "completed") -> None:
        self.finished_at = datetime.now(timezone.utc).isoformat()
        self.status = status


@dataclass
class OracleRecord:
    """Log entry for a single oracle evaluation."""

    oracle_type: str
    candidate_id: str
    raw_score: float
    normalized_score: float
    uncertainty_flag: bool
    inference_time_ms: float
    timestamp: str


@dataclass
class EpisodeRecord:
    """Log entry for a single RL episode."""

    episode_id: str
    iteration: int
    mean_composite: float
    best_composite: float
    diversity: float
    mode_collapse: bool
    kl_divergence: float
    retries: int
    wall_clock_s: float
    timestamp: str


# ---------------------------------------------------------------------------
# JSON logger
# ---------------------------------------------------------------------------


class StructuredLogger:
    """Append-only JSON-lines logger that writes to a file."""

    def __init__(self, log_dir: str | Path, run_id: str) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._run_log = self.log_dir / f"{run_id}_run.jsonl"
        self._oracle_log = self.log_dir / f"{run_id}_oracle.jsonl"
        self._episode_log = self.log_dir / f"{run_id}_episodes.jsonl"

    def _append(self, path: Path, record: dict[str, Any]) -> None:
        with open(path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def log_run(self, record: RunRecord) -> None:
        self._append(self._run_log, asdict(record))

    def log_oracle(self, record: OracleRecord) -> None:
        self._append(self._oracle_log, asdict(record))

    def log_episode(self, record: EpisodeRecord) -> None:
        self._append(self._episode_log, asdict(record))

    def log_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Generic event logger."""
        entry = {
            "event": event_type,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **data,
        }
        self._append(self._run_log, entry)


# ---------------------------------------------------------------------------
# Standard Python logger setup
# ---------------------------------------------------------------------------


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with a clean format."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(f"distilcas9.{name}")
