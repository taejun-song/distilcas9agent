"""Oracle base class per contracts/oracle-interface.md.

Every computational oracle implements ``score()`` and ``score_batch()``
returning ``OracleResult`` objects with a common interface.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class OracleResult:
    """Standardized oracle evaluation output."""

    raw_score: float
    normalized_score: float
    uncertainty_flag: bool = False
    inference_time_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class Oracle(ABC):
    """Abstract base for all computational oracles."""

    name: str = "base"

    @abstractmethod
    def score(self, candidate: Any) -> OracleResult:
        """Score a single candidate.

        Subclasses define the concrete input type (str for sequences,
        ndarray for coordinates, etc.).
        """

    def score_batch(self, candidates: Sequence[Any]) -> list[OracleResult]:
        """Score a batch of candidates.

        Default implementation loops over ``score()``; subclasses should
        override with a vectorized implementation when possible.
        """
        results: list[OracleResult] = []
        for c in candidates:
            t0 = time.perf_counter()
            result = self.score(c)
            elapsed = (time.perf_counter() - t0) * 1000
            result.inference_time_ms = elapsed
            results.append(result)
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
