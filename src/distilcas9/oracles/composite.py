"""Composite scorer combining oracle results per FR-013.

Weighting: 50% functional alignment, 30% structural integrity,
20% sequence novelty.  Also provides backbone validation (US1)
and batch evaluation (US5) pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from distilcas9.oracles.base import OracleResult
from distilcas9.oracles.esmfold import ESMFoldOracle
from distilcas9.oracles.proteinmpnn import ProteinMPNNOracle
from distilcas9.oracles.pam_activity import PAMActivityOracle
from distilcas9.data.reference_db import ReferenceCas9DB
from distilcas9.utils.config import RewardConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("oracle.composite")


@dataclass
class CompositeResult:
    """Full evaluation result for a single candidate."""

    composite_score: float
    functional_score: float
    structural_score: float
    novelty_score: float
    plddt: float
    hamming_distance: int
    cleavage_activity: float
    pam_compatibility: float
    best_pam: str
    designability: float
    passes_plddt: bool
    passes_novelty: bool
    metadata: dict[str, Any]


class CompositeScorer:
    """Combines ESMFold, ProteinMPNN, and PAM-activity oracles.

    Score formula (per contracts/oracle-interface.md):
        functional = 0.5 * (0.6 * cleavage_activity + 0.4 * pam_compatibility)
        structural  = 0.3 * esmfold_normalized
        novelty     = 0.2 * min(hamming, 400) / 400
        composite   = functional + structural + novelty
    """

    def __init__(
        self,
        esmfold: ESMFoldOracle | None = None,
        proteinmpnn: ProteinMPNNOracle | None = None,
        pam_oracle: PAMActivityOracle | None = None,
        reference_db: ReferenceCas9DB | None = None,
        config: RewardConfig | None = None,
    ) -> None:
        self.esmfold = esmfold
        self.proteinmpnn = proteinmpnn
        self.pam_oracle = pam_oracle
        self.reference_db = reference_db
        self.cfg = config or RewardConfig()

    def score(
        self,
        sequence: str,
        backbone_coords: np.ndarray | None = None,
    ) -> CompositeResult:
        """Score a single candidate (sequence + optional backbone)."""

        # --- Structural (ESMFold) ---
        plddt = 0.0
        structural_norm = 0.0
        esmfold_meta: dict[str, Any] = {}
        if self.esmfold is not None:
            esm_result = self.esmfold.score(sequence)
            plddt = esm_result.raw_score
            structural_norm = esm_result.normalized_score
            esmfold_meta = esm_result.metadata
            if backbone_coords is None and "backbone_coords" in esmfold_meta:
                backbone_coords = esmfold_meta["backbone_coords"]

        # --- Designability (ProteinMPNN) ---
        designability = 0.0
        if self.proteinmpnn is not None and backbone_coords is not None:
            mpnn_result = self.proteinmpnn.score(backbone_coords)
            designability = mpnn_result.normalized_score

        # --- Functional (PAM activity) ---
        cleavage = 0.0
        compatibility = 0.0
        best_pam = "unknown"
        if self.pam_oracle is not None:
            pam_result = self.pam_oracle.score(sequence)
            cleavage = pam_result.metadata.get("cleavage_activity", 0.0)
            compatibility = pam_result.metadata.get("compatibility_score", 0.0)
            best_pam = pam_result.metadata.get("best_pam", "unknown")

        # --- Novelty (Hamming) ---
        hamming = 0
        if self.reference_db is not None:
            hamming = self.reference_db.hamming_distance(sequence)
        novelty_norm = min(hamming, self.cfg.hamming_cap) / self.cfg.hamming_cap

        # --- Composite ---
        functional = self.cfg.functional_weight * (
            self.cfg.cleavage_sub_weight * cleavage
            + self.cfg.compatibility_sub_weight * compatibility
        )
        structural = self.cfg.structural_weight * structural_norm
        novelty = self.cfg.novelty_weight * novelty_norm
        composite = functional + structural + novelty

        return CompositeResult(
            composite_score=composite,
            functional_score=functional,
            structural_score=structural,
            novelty_score=novelty,
            plddt=plddt,
            hamming_distance=hamming,
            cleavage_activity=cleavage,
            pam_compatibility=compatibility,
            best_pam=best_pam,
            designability=designability,
            passes_plddt=plddt > self.cfg.plddt_threshold,
            passes_novelty=hamming > self.cfg.hamming_threshold,
            metadata=esmfold_meta,
        )

    def score_batch(
        self,
        sequences: Sequence[str],
        backbone_coords_list: Sequence[np.ndarray] | None = None,
    ) -> list[CompositeResult]:
        """Score a batch of candidates."""
        results = []
        for i, seq in enumerate(sequences):
            coords = None
            if backbone_coords_list is not None and i < len(backbone_coords_list):
                coords = backbone_coords_list[i]
            results.append(self.score(seq, coords))
        return results

    def validate_backbones(
        self,
        sequences: Sequence[str],
        plddt_threshold: float = 80.0,
        hamming_threshold: int = 200,
    ) -> list[dict[str, Any]]:
        """Validate a batch of candidates for US1: pLDDT + novelty.

        Returns per-candidate validation dict.
        """
        validated = []
        for seq in sequences:
            result = self.score(seq)
            validated.append({
                "sequence": seq[:50] + "..." if len(seq) > 50 else seq,
                "plddt": result.plddt,
                "hamming_distance": result.hamming_distance,
                "passes_plddt": result.plddt > plddt_threshold,
                "passes_novelty": result.hamming_distance > hamming_threshold,
                "is_valid": (
                    result.plddt > plddt_threshold
                    and result.hamming_distance > hamming_threshold
                ),
                "composite_score": result.composite_score,
            })
        n_valid = sum(1 for v in validated if v["is_valid"])
        logger.info(
            "Validated %d/%d candidates (pLDDT>%.0f, Hamming>%d)",
            n_valid,
            len(validated),
            plddt_threshold,
            hamming_threshold,
        )
        return validated

    def evaluate_batch(
        self,
        sequences: Sequence[str],
    ) -> list[CompositeResult]:
        """Full evaluation pipeline for US5 — score and rank candidates."""
        results = self.score_batch(sequences)
        results.sort(key=lambda r: r.composite_score, reverse=True)
        return results

    def rank_candidates(
        self,
        sequences: Sequence[str],
        plddt_threshold: float = 80.0,
        hamming_threshold: int = 200,
    ) -> tuple[list[CompositeResult], list[CompositeResult]]:
        """Score, filter, and rank candidates.

        Returns (passing, failing) tuples sorted by composite score.
        """
        results = self.score_batch(sequences)
        passing = [
            r for r in results
            if r.passes_plddt and r.passes_novelty
        ]
        failing = [
            r for r in results
            if not (r.passes_plddt and r.passes_novelty)
        ]
        passing.sort(key=lambda r: r.composite_score, reverse=True)
        failing.sort(key=lambda r: r.composite_score, reverse=True)
        return passing, failing
