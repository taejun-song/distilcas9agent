"""Mode collapse detection and diversity recovery mechanisms.

Detection: pairwise Hamming distance monitoring, single-linkage clustering.
Recovery: temperature boost, nucleus sampling adjustment, diversity bonus, replay injection.
"""

from __future__ import annotations

from distilcas9.utils.config import DiversityConfig
from distilcas9.utils.metrics import (
    batch_diversity,
    effective_sequence_count,
    pairwise_hamming_matrix,
)
from distilcas9.utils.logging import get_logger

import numpy as np

logger = get_logger("rl.diversity")


class DiversityMonitor:
    """Detect mode collapse and manage diversity recovery."""

    def __init__(self, config: DiversityConfig | None = None) -> None:
        self.cfg = config or DiversityConfig()
        self._last_sequences: list[str] = []
        self._recovery_active: bool = False
        self._temperature_bonus: float = 0.0

    def check(self, sequences: list[str]) -> dict:
        """Check diversity of a candidate batch.

        Returns dict with diversity metrics and collapse detection.
        """
        self._last_sequences = sequences

        diversity = batch_diversity(sequences)
        eff_count = effective_sequence_count(sequences)
        n = len(sequences)

        # Single-linkage clustering check
        collapse = False
        largest_cluster_frac = 0.0
        if n > 1:
            largest_cluster_frac = self._largest_cluster_fraction(sequences)
            collapse = largest_cluster_frac > self.cfg.cluster_threshold

        # Effective count check
        eff_ratio = eff_count / max(n, 1)
        if eff_ratio < self.cfg.min_effective_count:
            collapse = True

        if collapse and not self._recovery_active:
            logger.warning(
                "Mode collapse detected: diversity=%.3f, largest_cluster=%.1f%%, "
                "effective_count=%.1f/%d",
                diversity,
                largest_cluster_frac * 100,
                eff_count,
                n,
            )
            self._recovery_active = True
            self._temperature_bonus = self.cfg.temperature_boost
        elif not collapse and self._recovery_active:
            logger.info("Diversity recovered, deactivating recovery mode")
            self._recovery_active = False
            self._temperature_bonus = 0.0

        return {
            "diversity": diversity,
            "effective_count": eff_count,
            "largest_cluster_frac": largest_cluster_frac,
            "mode_collapse": collapse,
            "recovery_active": self._recovery_active,
            "temperature_bonus": self._temperature_bonus,
        }

    def _largest_cluster_fraction(self, sequences: list[str]) -> float:
        """Estimate largest cluster fraction via simple threshold clustering.

        Two sequences are in the same cluster if Hamming distance < 10% of length.
        Uses union-find for single-linkage clustering.
        """
        n = len(sequences)
        if n < 2:
            return 1.0

        seq_len = len(sequences[0])
        threshold = int(seq_len * 0.1)

        # Union-find
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        # Build clusters
        for i in range(n):
            for j in range(i + 1, min(i + 50, n)):  # limit comparisons for speed
                dist = sum(
                    sequences[i][k] != sequences[j][k]
                    for k in range(min(len(sequences[i]), len(sequences[j])))
                )
                if dist < threshold:
                    union(i, j)

        # Count cluster sizes
        clusters: dict[int, int] = {}
        for i in range(n):
            root = find(i)
            clusters[root] = clusters.get(root, 0) + 1

        return max(clusters.values()) / n

    @property
    def recovery_active(self) -> bool:
        return self._recovery_active

    @property
    def temperature_bonus(self) -> float:
        return self._temperature_bonus

    def diversity_bonus(self, sequences: list[str], rewards: list[float]) -> list[float]:
        """Add diversity bonus to rewards when recovery is active.

        Rewards sequences that are more distant from the batch centroid.
        """
        if not self._recovery_active:
            return rewards

        n = len(sequences)
        if n < 2:
            return rewards

        # Mean pairwise distance for each sequence
        bonuses = []
        for i in range(n):
            total_dist = 0
            count = 0
            for j in range(n):
                if i != j:
                    total_dist += sum(
                        sequences[i][k] != sequences[j][k]
                        for k in range(min(len(sequences[i]), len(sequences[j])))
                    )
                    count += 1
            avg_dist = total_dist / max(count, 1)
            seq_len = len(sequences[i])
            bonuses.append(avg_dist / max(seq_len, 1))

        # Normalize and add to rewards
        max_bonus = max(bonuses) if bonuses else 1.0
        return [
            r + self.cfg.diversity_bonus_weight * (b / max(max_bonus, 1e-8))
            for r, b in zip(rewards, bonuses)
        ]
