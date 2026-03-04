"""ESMFold structural oracle.

Predicts 3D structure from amino acid sequence and returns pLDDT
confidence as the quality metric.  Implements the Oracle interface.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from distilcas9.oracles.base import Oracle, OracleResult
from distilcas9.utils.logging import get_logger

logger = get_logger("oracle.esmfold")


class ESMFoldOracle(Oracle):
    """ESMFold-based structural prediction oracle.

    Returns ``raw_score`` = mean pLDDT (0-100) and
    ``normalized_score`` = pLDDT / 100.
    """

    name = "esmfold"

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = device
        self._model: Any = None

    def _load_model(self) -> None:
        """Lazy-load ESMFold to avoid import cost at startup."""
        if self._model is not None:
            return
        logger.info("Loading ESMFold model on %s", self.device)
        try:
            from transformers import EsmForProteinFolding
            self._model = EsmForProteinFolding.from_pretrained(
                "facebook/esmfold_v1"
            ).to(self.device)
            self._model.eval()
        except ImportError:
            logger.error("transformers with ESMFold support required")
            raise

    def score(self, sequence: str) -> OracleResult:
        """Predict structure and return pLDDT score."""
        self._load_model()
        t0 = time.perf_counter()

        from transformers import EsmTokenizer
        tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
        inputs = tokenizer(
            sequence, return_tensors="pt", add_special_tokens=False
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        plddt = outputs.plddt.squeeze()  # (L,)
        mean_plddt = float(plddt.mean().item())
        coords = outputs.positions[-1].squeeze().cpu().numpy()  # (L, 37, 3)

        elapsed = (time.perf_counter() - t0) * 1000

        # Extract backbone atoms (N=0, CA=1, C=2, O=3 in ESMFold ordering)
        backbone_coords = coords[:, :4, :]  # (L, 4, 3)

        return OracleResult(
            raw_score=mean_plddt,
            normalized_score=mean_plddt / 100.0,
            uncertainty_flag=mean_plddt < 50.0,
            inference_time_ms=elapsed,
            metadata={
                "per_residue_plddt": plddt.cpu().numpy().tolist(),
                "backbone_coords": backbone_coords,
            },
        )

    def score_batch(self, candidates: Sequence[str]) -> list[OracleResult]:
        """Score multiple sequences.

        ESMFold processes one sequence at a time due to variable length,
        so this iterates sequentially.
        """
        results = []
        for seq in candidates:
            try:
                results.append(self.score(seq))
            except Exception as e:
                logger.warning("ESMFold failed for sequence (len=%d): %s", len(seq), e)
                results.append(
                    OracleResult(
                        raw_score=0.0,
                        normalized_score=0.0,
                        uncertainty_flag=True,
                        metadata={"error": str(e)},
                    )
                )
        return results
