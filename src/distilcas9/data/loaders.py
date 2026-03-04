"""Data loaders for CRISPR-Cas Atlas and OpenCRISPR-1 benchmark datasets.

Provides ``CRISPRAtlasDataset`` and ``OpenCRISPR1Dataset`` that yield
protein sequences with associated metadata, usable both for training
and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from distilcas9.data.formats import read_fasta, read_json
from distilcas9.utils.logging import get_logger

logger = get_logger("loaders")


@dataclass
class ProteinRecord:
    """A single protein entry."""

    id: str
    sequence: str
    length: int
    metadata: dict

    @property
    def is_cas9(self) -> bool:
        return "cas9" in self.metadata.get("family", "").lower()


# ---------------------------------------------------------------------------
# CRISPR-Cas Atlas
# ---------------------------------------------------------------------------


class CRISPRAtlasDataset:
    """Loader for CRISPR-Cas Atlas sequences.

    Expects a directory with:
    - sequences.fasta  (protein sequences)
    - metadata.json    (optional per-sequence annotations)
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._records: list[ProteinRecord] = []
        self._load()

    def _load(self) -> None:
        fasta_path = self.data_dir / "sequences.fasta"
        if not fasta_path.exists():
            # Try alternate naming
            candidates = list(self.data_dir.glob("*.fasta")) + list(
                self.data_dir.glob("*.fa")
            )
            if not candidates:
                logger.warning("No FASTA files found in %s", self.data_dir)
                return
            fasta_path = candidates[0]

        meta_path = self.data_dir / "metadata.json"
        metadata: dict = {}
        if meta_path.exists():
            metadata = read_json(meta_path)

        records = read_fasta(fasta_path)
        for header, seq in records:
            rec_id = header.split()[0]
            self._records.append(
                ProteinRecord(
                    id=rec_id,
                    sequence=seq,
                    length=len(seq),
                    metadata=metadata.get(rec_id, {}),
                )
            )
        logger.info("Loaded %d sequences from CRISPR-Cas Atlas (%s)", len(self), fasta_path)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> ProteinRecord:
        return self._records[idx]

    def __iter__(self) -> Iterator[ProteinRecord]:
        return iter(self._records)

    def filter_by_length(
        self, min_len: int = 400, max_len: int = 1600
    ) -> list[ProteinRecord]:
        """Return records within the specified length range."""
        return [r for r in self._records if min_len <= r.length <= max_len]

    def cas9_only(self) -> list[ProteinRecord]:
        """Return only records annotated as Cas9 family."""
        return [r for r in self._records if r.is_cas9]


# ---------------------------------------------------------------------------
# OpenCRISPR-1 Benchmark
# ---------------------------------------------------------------------------


class OpenCRISPR1Dataset:
    """Loader for OpenCRISPR-1 benchmark data.

    Expects a directory with:
    - sequences.fasta      (benchmark protein sequences)
    - activity_scores.json (cleavage activity data keyed by sequence ID)
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._records: list[ProteinRecord] = []
        self._activity: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        fasta_path = self.data_dir / "sequences.fasta"
        if not fasta_path.exists():
            candidates = list(self.data_dir.glob("*.fasta")) + list(
                self.data_dir.glob("*.fa")
            )
            if not candidates:
                logger.warning("No FASTA files found in %s", self.data_dir)
                return
            fasta_path = candidates[0]

        activity_path = self.data_dir / "activity_scores.json"
        if activity_path.exists():
            self._activity = read_json(activity_path)

        records = read_fasta(fasta_path)
        for header, seq in records:
            rec_id = header.split()[0]
            meta = {"activity": self._activity.get(rec_id)}
            self._records.append(
                ProteinRecord(
                    id=rec_id,
                    sequence=seq,
                    length=len(seq),
                    metadata=meta,
                )
            )
        logger.info(
            "Loaded %d sequences from OpenCRISPR-1 (%s)", len(self), fasta_path
        )

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, idx: int) -> ProteinRecord:
        return self._records[idx]

    def __iter__(self) -> Iterator[ProteinRecord]:
        return iter(self._records)

    def median_activity(self) -> Optional[float]:
        """Compute median cleavage activity across the benchmark.

        This serves as the baseline threshold per FR-008 / SC-003.
        """
        scores = [
            r.metadata["activity"]
            for r in self._records
            if r.metadata.get("activity") is not None
        ]
        if not scores:
            return None
        scores.sort()
        n = len(scores)
        if n % 2 == 0:
            return (scores[n // 2 - 1] + scores[n // 2]) / 2
        return scores[n // 2]
