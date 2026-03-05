"""Reference Cas9 database for novelty scoring (FR-007).

Loads known natural Cas9 sequences from a FASTA file and provides
fast Hamming-distance lookups against the reference set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from distilcas9.data.formats import read_fasta
from distilcas9.utils.metrics import min_hamming_to_reference
from distilcas9.utils.logging import get_logger

logger = get_logger("reference_db")


class ReferenceCas9DB:
    """In-memory store of known natural Cas9 sequences."""

    def __init__(self) -> None:
        self._sequences: list[str] = []
        self._headers: list[str] = []

    @classmethod
    def from_fasta(cls, path: str | Path) -> ReferenceCas9DB:
        """Load reference sequences from a FASTA file."""
        db = cls()
        records = read_fasta(path)
        for header, seq in records:
            db._headers.append(header)
            db._sequences.append(seq.upper())
        logger.info("Loaded %d reference Cas9 sequences from %s", len(db), path)
        return db

    def __len__(self) -> int:
        return len(self._sequences)

    @property
    def sequences(self) -> list[str]:
        """All reference sequences."""
        return self._sequences

    def hamming_distance(self, query: str) -> int:
        """Minimum Hamming distance from *query* to any reference."""
        return min_hamming_to_reference(query.upper(), self._sequences)

    def is_novel(self, query: str, threshold: int = 200) -> bool:
        """Check whether *query* exceeds the novelty threshold."""
        return self.hamming_distance(query) > threshold

    def hamming_distances_batch(self, queries: Sequence[str]) -> list[int]:
        """Compute minimum Hamming distance for each query."""
        return [self.hamming_distance(q) for q in queries]
