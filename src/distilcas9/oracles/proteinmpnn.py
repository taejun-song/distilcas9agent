"""ProteinMPNN designability scoring oracle.

Takes backbone coordinates and returns a designability score
(negative log-likelihood of native sequence recovery).
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from distilcas9.oracles.base import Oracle, OracleResult
from distilcas9.utils.logging import get_logger

logger = get_logger("oracle.proteinmpnn")


class ProteinMPNNOracle(Oracle):
    """ProteinMPNN designability oracle.

    ``raw_score`` = negative log-likelihood (lower is more designable).
    ``normalized_score`` = batch-normalized to [0, 1] via min-max scaling.
    """

    name = "proteinmpnn"

    def __init__(self, device: str = "cuda:0", model_path: str | None = None) -> None:
        self.device = device
        self.model_path = model_path
        self._model: Any = None

    def _load_model(self) -> None:
        """Lazy-load ProteinMPNN weights."""
        if self._model is not None:
            return
        logger.info("Loading ProteinMPNN model on %s", self.device)
        try:
            # ProteinMPNN typically loaded from its own repo
            # This is a wrapper that adapts to available installation
            import importlib
            mpnn_mod = importlib.import_module("protein_mpnn_utils")
            self._model = mpnn_mod  # placeholder for actual loading
        except ImportError:
            logger.warning(
                "ProteinMPNN not installed; using stub scorer. "
                "Install from https://github.com/dauparas/ProteinMPNN"
            )
            self._model = "stub"

    def _score_single(self, backbone_coords: np.ndarray) -> tuple[float, dict]:
        """Score one backbone (L, 4, 3) -> (nll, metadata)."""
        self._load_model()

        if self._model == "stub":
            # Stub: return a pseudo-score based on coordinate variance
            coord_var = float(np.var(backbone_coords))
            nll = max(0.5, 3.0 - coord_var / 1000.0)
            return nll, {"stub": True, "coord_variance": coord_var}

        # Real ProteinMPNN scoring would go here
        # For now, raise so the stub path is used until ProteinMPNN is installed
        raise NotImplementedError("Full ProteinMPNN integration pending")

    def score(self, backbone_coords: np.ndarray) -> OracleResult:
        """Score a single backbone structure for designability."""
        t0 = time.perf_counter()
        nll, meta = self._score_single(backbone_coords)
        elapsed = (time.perf_counter() - t0) * 1000

        return OracleResult(
            raw_score=nll,
            normalized_score=0.0,  # normalized in batch context
            uncertainty_flag=meta.get("stub", False),
            inference_time_ms=elapsed,
            metadata=meta,
        )

    def score_batch(self, candidates: Sequence[np.ndarray]) -> list[OracleResult]:
        """Score a batch and apply min-max normalization across batch."""
        results = []
        for coords in candidates:
            try:
                results.append(self.score(coords))
            except Exception as e:
                logger.warning("ProteinMPNN scoring failed: %s", e)
                results.append(
                    OracleResult(
                        raw_score=float("inf"),
                        normalized_score=0.0,
                        uncertainty_flag=True,
                        metadata={"error": str(e)},
                    )
                )

        # Min-max normalize across batch (lower NLL = better = higher score)
        raw_scores = [r.raw_score for r in results if r.raw_score < float("inf")]
        if raw_scores:
            lo, hi = min(raw_scores), max(raw_scores)
            span = hi - lo if hi > lo else 1.0
            for r in results:
                if r.raw_score < float("inf"):
                    r.normalized_score = 1.0 - (r.raw_score - lo) / span
                else:
                    r.normalized_score = 0.0

        return results
