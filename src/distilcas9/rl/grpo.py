"""GRPO (Group Relative Policy Optimization) algorithm.

Variance-reduced REINFORCE variant that eliminates the need for a
separate value network by normalizing advantages within groups of
candidates.  From research.md R3.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from distilcas9.utils.config import RLConfig
from distilcas9.utils.logging import get_logger, EpisodeRecord, StructuredLogger
from datetime import datetime, timezone

logger = get_logger("rl.grpo")


class GRPO:
    """Group Relative Policy Optimization.

    Within-batch advantage normalization over groups of candidates.
    KL penalty against a frozen reference policy prevents collapse.
    """

    def __init__(
        self,
        policy: nn.Module,
        ref_policy: nn.Module,
        config: RLConfig | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.policy = policy
        self.ref_policy = ref_policy
        self.cfg = config or RLConfig()
        self.device = device

        for p in self.ref_policy.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.cfg.grpo.learning_rate,
        )

    def _compute_log_probs(
        self,
        model: nn.Module,
        tokens: torch.Tensor,
        trunk_repr: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-sequence log probabilities."""
        if hasattr(model, "sequence_head"):
            logits = model.sequence_head(trunk_repr)
        else:
            logits = model(trunk_repr)
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        return token_log_probs.sum(dim=-1) / tokens.shape[1]

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """Within-group advantage normalization.

        Splits rewards into groups and normalizes within each group.
        """
        B = rewards.shape[0]
        gs = self.cfg.grpo.group_size
        n_groups = max(1, B // gs)
        advantages = torch.zeros_like(rewards)

        for g in range(n_groups):
            start = g * gs
            end = min(start + gs, B)
            group = rewards[start:end]
            mean = group.mean()
            std = group.std().clamp(min=1e-8)
            advantages[start:end] = (group - mean) / std

        return advantages

    def update_step(
        self,
        tokens: torch.Tensor,
        rewards: torch.Tensor,
        trunk_repr_fn: callable,
    ) -> dict[str, float]:
        """Single GRPO policy gradient update.

        Args:
            tokens: (B, L) generated token sequences.
            rewards: (B,) composite reward scores.
            trunk_repr_fn: callable(tokens) -> (B, L, dim).

        Returns:
            Metrics dict.
        """
        self.policy.train()
        tokens = tokens.to(self.device)
        rewards = rewards.to(self.device)

        trunk_repr = trunk_repr_fn(tokens)

        # Policy log-probs
        pi_log_probs = self._compute_log_probs(self.policy, tokens, trunk_repr)

        # Reference log-probs
        with torch.no_grad():
            ref_log_probs = self._compute_log_probs(self.ref_policy, tokens, trunk_repr)

        # KL divergence
        kl = pi_log_probs - ref_log_probs

        # Advantages
        advantages = self.compute_advantages(rewards)

        # GRPO loss: -advantage * log_prob + kl_coeff * kl
        policy_loss = -(advantages * pi_log_probs).mean()
        kl_loss = self.cfg.grpo.kl_coeff * kl.mean()
        loss = policy_loss + kl_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.cfg.grpo.clip_epsilon
        )
        self.optimizer.step()

        return {
            "policy_loss": float(policy_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "total_loss": float(loss.item()),
            "kl_divergence": float(kl.mean().item()),
            "mean_advantage": float(advantages.mean().item()),
            "mean_reward": float(rewards.mean().item()),
            "best_reward": float(rewards.max().item()),
        }

    def run_episode(
        self,
        generate_fn: callable,
        score_fn: callable,
        trunk_repr_fn: callable,
        tokenize_fn: callable,
        batch_size: int = 256,
    ) -> dict[str, float]:
        """Run a single RL episode.

        1. Generate candidate sequences
        2. Score with oracles
        3. Compute GRPO update

        Returns episode metrics.
        """
        t0 = time.perf_counter()

        # Generate
        sequences = generate_fn(batch_size)

        # Score
        scores = score_fn(sequences)

        # Tokenize
        tokens = tokenize_fn(sequences)

        # Rewards tensor
        rewards = torch.tensor(scores, dtype=torch.float32)

        # GRPO update
        metrics = self.update_step(tokens, rewards, trunk_repr_fn)
        metrics["wall_clock_s"] = time.perf_counter() - t0
        metrics["n_candidates"] = len(sequences)

        return metrics

    def optimize(
        self,
        generate_fn: callable,
        score_fn: callable,
        trunk_repr_fn: callable,
        tokenize_fn: callable,
        diversity_checker: Optional[callable] = None,
        agentic_controller: Optional[callable] = None,
        slogger: Optional[StructuredLogger] = None,
        batch_size: int = 256,
        max_iterations: int = 100,
        checkpoint_fn: Optional[callable] = None,
    ) -> list[dict[str, float]]:
        """Full RL optimization loop.

        For each iteration:
        1. Generate batch → oracle evaluation → compute rewards
        2. GRPO policy update
        3. Diversity check → recovery if needed
        4. Agentic correction if needed
        5. Log episode → checkpoint
        """
        history = []

        for it in range(max_iterations):
            # Run episode
            metrics = self.run_episode(
                generate_fn, score_fn, trunk_repr_fn, tokenize_fn, batch_size
            )
            metrics["iteration"] = it

            # Diversity check
            if diversity_checker is not None:
                div_info = diversity_checker()
                metrics.update(div_info)

            # Agentic correction
            if agentic_controller is not None:
                correction = agentic_controller(metrics)
                metrics["retries"] = correction.get("retries", 0)

            history.append(metrics)

            # Structured logging
            if slogger is not None:
                slogger.log_episode(EpisodeRecord(
                    episode_id=f"ep_{it:04d}",
                    iteration=it,
                    mean_composite=metrics["mean_reward"],
                    best_composite=metrics["best_reward"],
                    diversity=metrics.get("diversity", 0.0),
                    mode_collapse=metrics.get("mode_collapse", False),
                    kl_divergence=metrics["kl_divergence"],
                    retries=metrics.get("retries", 0),
                    wall_clock_s=metrics["wall_clock_s"],
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ))

            # Checkpoint
            if checkpoint_fn and (it + 1) % self.cfg.checkpoint_every == 0:
                checkpoint_fn(it)

            logger.info(
                "Iter %d/%d: reward=%.4f (best=%.4f), KL=%.4f, %.1fs",
                it + 1, max_iterations,
                metrics["mean_reward"], metrics["best_reward"],
                metrics["kl_divergence"], metrics["wall_clock_s"],
            )

        return history
