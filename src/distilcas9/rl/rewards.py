"""Composite reward function for the RL loop.

Weighting: 50% functional + 30% structural + 20% novelty.
Soft threshold shaping at pLDDT=80 and Hamming=200 boundaries.
Curriculum: structural-only first 20 iterations, then add functional, then novelty.
"""

from __future__ import annotations

import math

from distilcas9.utils.config import RewardConfig, CurriculumConfig


def compute_reward(
    plddt: float,
    cleavage_activity: float,
    pam_compatibility: float,
    hamming_distance: float,
    config: RewardConfig | None = None,
    curriculum: CurriculumConfig | None = None,
    iteration: int = 0,
) -> float:
    """Compute composite reward for a single candidate.

    Uses soft threshold shaping (sigmoid) at filter boundaries
    rather than hard binary gates.
    """
    cfg = config or RewardConfig()
    cur = curriculum or CurriculumConfig()

    # --- Structural component ---
    structural = plddt / 100.0
    if cfg.soft_shaping:
        # Sigmoid shaping centered at threshold
        structural = structural * _sigmoid_gate(plddt, cfg.plddt_threshold, steepness=0.5)

    # --- Functional component ---
    functional = (
        cfg.cleavage_sub_weight * cleavage_activity
        + cfg.compatibility_sub_weight * pam_compatibility
    )

    # --- Novelty component ---
    novelty = min(hamming_distance, cfg.hamming_cap) / cfg.hamming_cap
    if cfg.soft_shaping:
        novelty = novelty * _sigmoid_gate(
            hamming_distance, cfg.hamming_threshold, steepness=0.05
        )

    # --- Curriculum weighting ---
    if iteration < cur.structural_only_until:
        # Structural only
        return structural
    elif iteration < cur.add_novelty_at:
        # Structural + functional
        total_w = cfg.structural_weight + cfg.functional_weight
        return (cfg.structural_weight * structural + cfg.functional_weight * functional) / total_w
    else:
        # Full composite
        return (
            cfg.functional_weight * functional
            + cfg.structural_weight * structural
            + cfg.novelty_weight * novelty
        )


def compute_reward_batch(
    plddts: list[float],
    cleavage_activities: list[float],
    pam_compatibilities: list[float],
    hamming_distances: list[float],
    config: RewardConfig | None = None,
    curriculum: CurriculumConfig | None = None,
    iteration: int = 0,
) -> list[float]:
    """Compute rewards for a batch of candidates."""
    return [
        compute_reward(p, c, pm, h, config, curriculum, iteration)
        for p, c, pm, h in zip(
            plddts, cleavage_activities, pam_compatibilities, hamming_distances
        )
    ]


def _sigmoid_gate(value: float, threshold: float, steepness: float = 0.5) -> float:
    """Smooth sigmoid gate centered at *threshold*.

    Returns ~0 for values well below threshold, ~1 for values above.
    """
    x = steepness * (value - threshold)
    return 1.0 / (1.0 + math.exp(-x))
