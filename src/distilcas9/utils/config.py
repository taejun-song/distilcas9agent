"""Global configuration for the distilcas9 pipeline.

Centralized dataclasses covering generation, distillation, RL, oracle,
and runtime hyperparameters.  All public fields carry type annotations
and sensible defaults so that a bare ``GenerationConfig()`` is immediately
usable on an H200 GPU.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@dataclass
class GenerationConfig:
    """Parameters for backbone + sequence generation."""

    target_length: int = 1300
    batch_size: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    pam_preferences: list[str] = field(default_factory=lambda: ["NGG"])
    domain_topology: Optional[str] = None
    max_retries: int = 3
    seed: int = 42
    device: str = "cuda:0"


# ---------------------------------------------------------------------------
# Distillation
# ---------------------------------------------------------------------------

@dataclass
class SiDConfig:
    """Score Identity Distillation hyperparameters."""

    progressive_steps: list[int] = field(default_factory=lambda: [50, 25, 12, 4])
    sid_target_steps: int = 1
    fake_net_inner_steps: int = 5
    translation_loss_weight: float = 1.0
    rotation_loss_weight: float = 1.0
    structural_reg_weight: float = 0.1
    learning_rate: float = 1e-4
    total_training_steps: int = 50000


@dataclass
class LogitKLConfig:
    """KL logit distillation hyperparameters (sequence + inverse folding)."""

    temperature: float = 2.0
    kl_weight: float = 1.0
    length_normalize: bool = True
    learning_rate: float = 2e-5


@dataclass
class DistillationConfig:
    """Multi-task distillation trainer settings."""

    sid: SiDConfig = field(default_factory=SiDConfig)
    logit_kl: LogitKLConfig = field(default_factory=LogitKLConfig)
    grad_norm: bool = True
    pcgrad_threshold: float = -0.3
    plddt_loss_weight: float = 0.5
    staged_order: list[str] = field(
        default_factory=lambda: ["structure", "af3_structure", "inverse_folding", "sequence", "joint"]
    )
    checkpoint_every: int = 5000
    batch_size: int = 4
    device: str = "cuda:0"


# ---------------------------------------------------------------------------
# RL
# ---------------------------------------------------------------------------

@dataclass
class GRPOConfig:
    """GRPO algorithm hyperparameters."""

    group_size: int = 16
    kl_coeff: float = 0.05
    clip_epsilon: float = 0.2
    gradient_clip: float = 1.0
    learning_rate: float = 1e-5
    warmup_steps: int = 10


@dataclass
class DPOConfig:
    """DPO alignment hyperparameters."""

    beta: float = 0.1
    beta_final: float = 0.1
    learning_rate: float = 2e-6
    top_fraction: float = 0.1
    bottom_fraction: float = 0.1
    length_normalize: bool = True
    replay_fraction: float = 0.3
    gradient_steps_per_episode: int = 4
    effective_batch_size: int = 64


@dataclass
class RewardConfig:
    """Composite reward weights and shaping."""

    functional_weight: float = 0.5
    structural_weight: float = 0.3
    novelty_weight: float = 0.2
    plddt_threshold: float = 80.0
    hamming_threshold: float = 200.0
    hamming_cap: float = 400.0
    soft_shaping: bool = True
    cleavage_sub_weight: float = 0.6
    compatibility_sub_weight: float = 0.4


@dataclass
class DiversityConfig:
    """Mode collapse detection and recovery."""

    cluster_threshold: float = 0.30
    min_effective_count: float = 0.5
    temperature_boost: float = 0.3
    diversity_bonus_weight: float = 0.05
    replay_injection_fraction: float = 0.1


@dataclass
class CurriculumConfig:
    """Reward curriculum schedule."""

    structural_only_until: int = 20
    add_functional_at: int = 20
    add_novelty_at: int = 40


@dataclass
class RLConfig:
    """Top-level RL configuration."""

    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    diversity: DiversityConfig = field(default_factory=DiversityConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    max_iterations: int = 100
    checkpoint_every: int = 10
    batch_size: int = 256
    device: str = "cuda:0"
    seed: int = 42
    use_proxy_oracle: bool = False
    proxy_validation_every: int = 10
    proxy_drift_threshold: float = 15.0

    def get_temperature(self, step: int, total_steps: int) -> float:
        """Cosine annealing temperature schedule."""
        if total_steps <= 0:
            return 0.8
        t = min(step / total_steps, 1.0)
        return 0.5 + 0.3 * (1 + math.cos(math.pi * t)) / 2


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------

@dataclass
class OracleConfig:
    """Computational oracle settings."""

    esmfold_device: str = "cuda:0"
    proteinmpnn_device: str = "cuda:0"
    pam_device: str = "cuda:0"
    pam_checkpoint: Optional[str] = None
    reference_db_path: Optional[str] = None
    retry_attempts: int = 3
    retry_backoff: float = 2.0
    timeout_seconds: float = 300.0


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """Top-level pipeline configuration aggregating all sub-configs."""

    generation: GenerationConfig = field(default_factory=GenerationConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    output_dir: str = "./output"
    log_level: str = "INFO"
    seed: int = 42
    mixed_precision: bool = True
    gradient_checkpointing: bool = False
    resume_checkpoint: Optional[str] = None

    def save(self, path: str | Path) -> None:
        """Serialize config to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        """Deserialize config from JSON."""
        data = json.loads(Path(path).read_text())
        return cls(
            generation=GenerationConfig(**data.get("generation", {})),
            distillation=DistillationConfig(
                sid=SiDConfig(**data.get("distillation", {}).get("sid", {})),
                logit_kl=LogitKLConfig(**data.get("distillation", {}).get("logit_kl", {})),
                **{
                    k: v
                    for k, v in data.get("distillation", {}).items()
                    if k not in ("sid", "logit_kl")
                },
            ),
            rl=RLConfig(
                grpo=GRPOConfig(**data.get("rl", {}).get("grpo", {})),
                dpo=DPOConfig(**data.get("rl", {}).get("dpo", {})),
                reward=RewardConfig(**data.get("rl", {}).get("reward", {})),
                diversity=DiversityConfig(**data.get("rl", {}).get("diversity", {})),
                curriculum=CurriculumConfig(**data.get("rl", {}).get("curriculum", {})),
                **{
                    k: v
                    for k, v in data.get("rl", {}).items()
                    if k not in ("grpo", "dpo", "reward", "diversity", "curriculum")
                },
            ),
            oracle=OracleConfig(**data.get("oracle", {})),
            **{
                k: v
                for k, v in data.items()
                if k not in ("generation", "distillation", "rl", "oracle")
            },
        )
