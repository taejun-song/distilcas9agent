"""Direct Preference Optimization (DPO) for sequence alignment.

Aligns the student's sequence generator with the OpenCRISPR-1 functional
profile using oracle-ranked preference pairs.

Key details (from research.md R2):
- Preference pairs: top 10% vs bottom 10% of batch by composite oracle score
- Score margin weighting: weight loss by (score_chosen - score_rejected)
- beta = 0.1, LR = 2e-6, length normalization
- Rolling replay buffer (30% historical, 70% fresh)
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from distilcas9.utils.config import DPOConfig
from distilcas9.utils.logging import get_logger

logger = get_logger("rl.dpo")


@dataclass
class PreferencePair:
    """A single chosen/rejected preference pair."""

    chosen_tokens: torch.Tensor       # (L,) int
    rejected_tokens: torch.Tensor     # (L,) int
    chosen_score: float
    rejected_score: float
    backbone_coords: Optional[torch.Tensor] = None  # (L, 4, 3)


class ReplayBuffer:
    """Rolling buffer of high-margin historical preference pairs."""

    def __init__(self, max_size: int = 10000) -> None:
        self._buffer: deque[PreferencePair] = deque(maxlen=max_size)

    def add(self, pairs: list[PreferencePair]) -> None:
        self._buffer.extend(pairs)

    def sample(self, n: int) -> list[PreferencePair]:
        if len(self._buffer) < n:
            return list(self._buffer)
        return random.sample(list(self._buffer), n)

    def __len__(self) -> int:
        return len(self._buffer)


class DPOTrainer:
    """DPO alignment trainer for sequence generation.

    Uses the DPO loss to align the policy model toward sequences that
    receive higher oracle scores, using a frozen reference model.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        ref_model: nn.Module,
        config: DPOConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.policy = policy_model
        self.ref = ref_model
        self.cfg = config or DPOConfig()
        self.device = device

        # Freeze reference model
        for p in self.ref.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.cfg.learning_rate,
        )
        self.replay = ReplayBuffer()

    def _log_probs(
        self,
        model: nn.Module,
        tokens: torch.Tensor,       # (B, L)
        trunk_repr: torch.Tensor,   # (B, L, dim)
    ) -> torch.Tensor:
        """Compute per-sequence log probabilities under the model's sequence head.

        Returns (B,) log-probs (optionally length-normalized).
        """
        # Get logits from the sequence head
        if hasattr(model, "sequence_head"):
            logits = model.sequence_head(trunk_repr)  # (B, L, V)
        else:
            logits = model(trunk_repr)

        # Compute per-token log-probs
        log_probs = F.log_softmax(logits, dim=-1)
        # Gather the log-prob of the actual tokens
        token_log_probs = log_probs.gather(
            -1, tokens.unsqueeze(-1)
        ).squeeze(-1)  # (B, L)

        # Sum over sequence length
        seq_log_probs = token_log_probs.sum(dim=-1)  # (B,)

        if self.cfg.length_normalize:
            seq_log_probs = seq_log_probs / tokens.shape[1]

        return seq_log_probs

    def construct_pairs(
        self,
        sequences: list[str],
        scores: list[float],
        backbone_coords: Optional[list[torch.Tensor]] = None,
        tokenizer_fn: Optional[callable] = None,
    ) -> list[PreferencePair]:
        """Construct preference pairs from oracle-scored candidates.

        Top fraction vs bottom fraction by score.
        """
        n = len(sequences)
        top_k = max(1, int(n * self.cfg.top_fraction))
        bottom_k = max(1, int(n * self.cfg.bottom_fraction))

        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        top_indices = [i for i, _ in indexed[:top_k]]
        bottom_indices = [i for i, _ in indexed[-bottom_k:]]

        pairs = []
        for ti in top_indices:
            for bi in bottom_indices:
                chosen_tokens = self._tokenize(sequences[ti])
                rejected_tokens = self._tokenize(sequences[bi])
                coords = None
                if backbone_coords is not None:
                    coords = backbone_coords[ti]
                pairs.append(PreferencePair(
                    chosen_tokens=chosen_tokens,
                    rejected_tokens=rejected_tokens,
                    chosen_score=scores[ti],
                    rejected_score=scores[bi],
                    backbone_coords=coords,
                ))
        return pairs

    def _tokenize(self, sequence: str) -> torch.Tensor:
        """Convert amino acid string to token tensor."""
        from distilcas9.models.student_agent import AA_VOCAB
        return torch.tensor(
            [AA_VOCAB.index(c) if c in AA_VOCAB else 20 for c in sequence],
            dtype=torch.long,
        )

    def train_step(
        self,
        pairs: list[PreferencePair],
        trunk_repr_fn: callable,
    ) -> dict[str, float]:
        """Run one DPO gradient step on a batch of preference pairs.

        Args:
            pairs: preference pairs to train on.
            trunk_repr_fn: callable(tokens) -> (B, L, dim) trunk representations.

        Returns:
            Dict with loss and metrics.
        """
        self.policy.train()

        # Mix in replay buffer pairs
        n_replay = int(len(pairs) * self.cfg.replay_fraction)
        replay_pairs = self.replay.sample(n_replay) if len(self.replay) > 0 else []
        all_pairs = pairs + replay_pairs

        if not all_pairs:
            return {"loss": 0.0, "n_pairs": 0}

        # Stack into batches
        chosen_tokens = torch.stack([p.chosen_tokens for p in all_pairs]).to(self.device)
        rejected_tokens = torch.stack([p.rejected_tokens for p in all_pairs]).to(self.device)

        # Get trunk representations
        chosen_repr = trunk_repr_fn(chosen_tokens)
        rejected_repr = trunk_repr_fn(rejected_tokens)

        # Policy log-probs
        pi_chosen = self._log_probs(self.policy, chosen_tokens, chosen_repr)
        pi_rejected = self._log_probs(self.policy, rejected_tokens, rejected_repr)

        # Reference log-probs (no grad)
        with torch.no_grad():
            ref_chosen = self._log_probs(self.ref, chosen_tokens, chosen_repr)
            ref_rejected = self._log_probs(self.ref, rejected_tokens, rejected_repr)

        # DPO loss: -log(sigma(beta * (log_ratio_chosen - log_ratio_rejected)))
        log_ratio_chosen = pi_chosen - ref_chosen
        log_ratio_rejected = pi_rejected - ref_rejected

        # Score margin weighting
        margins = torch.tensor(
            [p.chosen_score - p.rejected_score for p in all_pairs],
            device=self.device,
        )
        margins = margins / (margins.abs().max() + 1e-8)  # normalize

        logits = self.cfg.beta * (log_ratio_chosen - log_ratio_rejected)
        loss = -F.logsigmoid(logits)
        loss = (loss * margins.clamp(min=0.1)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()

        # Add high-margin pairs to replay
        self.replay.add([
            p for p in pairs
            if p.chosen_score - p.rejected_score > 0.1
        ])

        return {
            "loss": float(loss.item()),
            "n_pairs": len(all_pairs),
            "mean_margin": float(margins.mean().item()),
            "mean_log_ratio": float((log_ratio_chosen - log_ratio_rejected).mean().item()),
        }

    def align(
        self,
        policy_model: nn.Module,
        generate_fn: callable,
        score_fn: callable,
        trunk_repr_fn: callable,
        num_episodes: int = 10,
        batch_size: int = 256,
    ) -> list[dict[str, float]]:
        """Run multi-episode DPO alignment loop.

        1. Generate batch of sequences
        2. Score with oracles
        3. Construct preference pairs
        4. Run DPO gradient steps
        5. Repeat

        Returns list of per-episode metrics.
        """
        self.policy = policy_model
        history = []

        for ep in range(num_episodes):
            # Generate
            sequences = generate_fn(batch_size)
            # Score
            scores = score_fn(sequences)
            # Construct pairs
            pairs = self.construct_pairs(sequences, scores)

            # Multiple gradient steps per episode
            ep_losses = []
            for _ in range(self.cfg.gradient_steps_per_episode):
                metrics = self.train_step(pairs, trunk_repr_fn)
                ep_losses.append(metrics["loss"])

            ep_metrics = {
                "episode": ep,
                "mean_loss": sum(ep_losses) / len(ep_losses) if ep_losses else 0.0,
                "n_pairs": len(pairs),
                "replay_size": len(self.replay),
                "mean_score": sum(scores) / len(scores) if scores else 0.0,
            }
            history.append(ep_metrics)
            logger.info(
                "DPO ep %d: loss=%.4f, pairs=%d, mean_score=%.4f",
                ep, ep_metrics["mean_loss"], len(pairs), ep_metrics["mean_score"],
            )

        return history
