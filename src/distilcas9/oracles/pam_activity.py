"""PAM-activity predictor oracle.

Extends the gencas9 PAMPredictor (ESM2-based) with:
- Quantitative k_obs regression head (from HT-PAMDA data)
- PAM sequence input embedding for per-PAM scoring
- Uncertainty estimation via MC dropout
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from distilcas9.oracles.base import Oracle, OracleResult
from distilcas9.utils.logging import get_logger

logger = get_logger("oracle.pam_activity")

PAM_CLASSES = ["NGG", "NGA", "NAG", "NNGRRT", "NNNNGATT", "NNNNRYAC", "OTHER"]


class PAMActivityPredictor(nn.Module):
    """ESM2-based PAM activity predictor with three heads.

    Heads:
    1. Binary — NGG vs non-NGG (from gencas9)
    2. Multiclass — 7 PAM classes (from gencas9)
    3. Regression — quantitative k_obs prediction (new)

    Supports per-PAM scoring via PAM sequence embedding input.
    """

    def __init__(
        self,
        base_model: str = "facebook/esm2_t33_650M_UR50D",
        hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_encoder: bool = True,
        pam_embed_dim: int = 32,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(base_model, trust_remote_code=True)
        self.hidden_size: int = self.encoder.config.hidden_size

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # PAM sequence embedding (4 nucleotides × max PAM length 8)
        self.pam_embed = nn.Embedding(5, pam_embed_dim)  # A,C,G,T,pad
        self.pam_proj = nn.Linear(pam_embed_dim * 8, hidden_dim)

        combined_dim = self.hidden_size + hidden_dim

        # Head 1: binary NGG classification (from gencas9)
        self.binary_head = nn.Sequential(
            nn.Linear(self.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Head 2: multiclass PAM classification (from gencas9)
        self.multiclass_head = nn.Sequential(
            nn.Linear(self.hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(PAM_CLASSES)),
        )

        # Head 3: k_obs regression (new — per-PAM quantitative activity)
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._nuc_to_idx = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _encode_pam(self, pam_seqs: list[str], device: torch.device) -> torch.Tensor:
        """Encode PAM sequences to embeddings."""
        max_len = 8
        batch = []
        for pam in pam_seqs:
            indices = [self._nuc_to_idx.get(c, 4) for c in pam.upper()[:max_len]]
            indices += [4] * (max_len - len(indices))
            batch.append(indices)
        idx_tensor = torch.tensor(batch, dtype=torch.long, device=device)
        embedded = self.pam_embed(idx_tensor)  # (B, 8, pam_embed_dim)
        return self.pam_proj(embedded.flatten(1))  # (B, hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pam_sequences: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Returns (binary_logits, multiclass_logits, k_obs_pred).
        k_obs_pred is None if pam_sequences is not provided.
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # CLS token

        binary_logits = self.binary_head(pooled).squeeze(-1)
        multiclass_logits = self.multiclass_head(pooled)

        k_obs_pred = None
        if pam_sequences is not None:
            pam_embed = self._encode_pam(pam_sequences, pooled.device)
            combined = torch.cat([pooled, pam_embed], dim=-1)
            k_obs_pred = self.regression_head(combined).squeeze(-1)

        return binary_logits, multiclass_logits, k_obs_pred


class PAMActivityOracle(Oracle):
    """Oracle wrapper around PAMActivityPredictor.

    ``raw_score`` = predicted k_obs for the best PAM.
    ``normalized_score`` = clipped k_obs mapped to [0, 1].
    """

    name = "pam_activity"

    def __init__(
        self,
        device: str = "cuda:0",
        checkpoint_path: str | None = None,
        mc_dropout_samples: int = 5,
    ) -> None:
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.mc_dropout_samples = mc_dropout_samples
        self._model: PAMActivityPredictor | None = None
        self._tokenizer: Any = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        logger.info("Loading PAM-activity predictor on %s", self.device)
        from transformers import AutoTokenizer

        self._model = PAMActivityPredictor().to(self.device)
        if self.checkpoint_path:
            state = torch.load(self.checkpoint_path, map_location=self.device)
            self._model.load_state_dict(state, strict=False)
            logger.info("Loaded checkpoint from %s", self.checkpoint_path)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(
            "facebook/esm2_t33_650M_UR50D"
        )

    def score(self, sequence: str) -> OracleResult:
        """Score a single Cas9 sequence for PAM activity."""
        self._load_model()
        assert self._model is not None
        assert self._tokenizer is not None
        t0 = time.perf_counter()

        encoding = self._tokenizer(
            sequence,
            padding=True,
            truncation=True,
            max_length=1536,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            binary_logits, mc_logits, _ = self._model(input_ids, attention_mask)

        binary_prob = float(torch.sigmoid(binary_logits).item())
        mc_probs = torch.softmax(mc_logits, dim=-1).squeeze().cpu().numpy()
        best_pam_idx = int(np.argmax(mc_probs))
        best_pam = PAM_CLASSES[best_pam_idx]

        # Score each PAM via regression head
        k_obs_profile: dict[str, float] = {}
        for pam in PAM_CLASSES[:6]:  # skip OTHER
            with torch.no_grad():
                _, _, k_pred = self._model(
                    input_ids, attention_mask, pam_sequences=[pam]
                )
            if k_pred is not None:
                k_obs_profile[pam] = float(k_pred.item())

        best_k_obs = max(k_obs_profile.values()) if k_obs_profile else 0.0

        # MC dropout uncertainty estimation
        uncertainty = False
        if self.mc_dropout_samples > 1:
            self._model.train()  # enable dropout
            mc_scores = []
            for _ in range(self.mc_dropout_samples):
                with torch.no_grad():
                    _, _, k = self._model(
                        input_ids, attention_mask, pam_sequences=[best_pam]
                    )
                if k is not None:
                    mc_scores.append(float(k.item()))
            self._model.eval()
            if mc_scores:
                uncertainty = float(np.std(mc_scores)) > 0.3

        elapsed = (time.perf_counter() - t0) * 1000

        # Normalize: clamp k_obs to [0, 2] then map to [0, 1]
        normalized = min(max(best_k_obs, 0.0), 2.0) / 2.0

        return OracleResult(
            raw_score=best_k_obs,
            normalized_score=normalized,
            uncertainty_flag=uncertainty,
            inference_time_ms=elapsed,
            metadata={
                "best_pam": best_pam,
                "ngg_probability": binary_prob,
                "pam_confidence": float(mc_probs[best_pam_idx]),
                "k_obs_profile": k_obs_profile,
                "compatibility_score": float(mc_probs[best_pam_idx]),
                "cleavage_activity": normalized,
            },
        )

    def score_batch(self, candidates: Sequence[str]) -> list[OracleResult]:
        """Score multiple sequences."""
        results = []
        for seq in candidates:
            try:
                results.append(self.score(seq))
            except Exception as e:
                logger.warning("PAM scoring failed for seq (len=%d): %s", len(seq), e)
                results.append(
                    OracleResult(
                        raw_score=0.0,
                        normalized_score=0.0,
                        uncertainty_flag=True,
                        metadata={"error": str(e)},
                    )
                )
        return results
