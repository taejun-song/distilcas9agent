"""Optimize subcommand: agentic RL loop for iterative Cas9 design improvement.

End-to-end pipeline:
  Load student → generate batch → oracle evaluation → GRPO update →
  diversity check → agentic correction → log → checkpoint
"""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from distilcas9.data.formats import write_fasta, write_json, write_scores_csv
from distilcas9.data.reference_db import ReferenceCas9DB
from distilcas9.models.student_agent import StudentAgent, AA_VOCAB
from distilcas9.oracles.composite import CompositeScorer
from distilcas9.oracles.esmfold import ESMFoldOracle
from distilcas9.oracles.pam_activity import PAMActivityOracle
from distilcas9.oracles.proteinmpnn import ProteinMPNNOracle
from distilcas9.rl.agentic_controller import AgenticController
from distilcas9.rl.diversity import DiversityMonitor
from distilcas9.rl.grpo import GRPO
from distilcas9.rl.rewards import compute_reward_batch
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.optimize")


def run_optimize(
    cfg: PipelineConfig,
    checkpoint_path: str = "",
    resume: bool = False,
) -> None:
    """Execute the agentic RL optimization loop (US3).

    1. Load student model (policy + frozen reference copy)
    2. Initialize oracles, diversity monitor, agentic controller
    3. Run GRPO optimization for N iterations
    4. Save checkpoints, metrics, and best candidates
    """
    run_id = f"opt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="optimize",
        config={"rl": {"max_iterations": cfg.rl.max_iterations, "batch_size": cfg.rl.batch_size}},
        seed=cfg.rl.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    device = cfg.rl.device
    torch.manual_seed(cfg.rl.seed)

    # --- Load models ---
    logger.info("Loading student model from %s", checkpoint_path)
    policy = StudentAgent()
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(state, strict=False)
    policy.to(device)

    ref_policy = StudentAgent()
    ref_policy.load_state_dict(policy.state_dict())
    ref_policy.to(device)
    ref_policy.eval()

    # --- Initialize oracles ---
    esmfold = ESMFoldOracle(device=cfg.oracle.esmfold_device)
    proteinmpnn = ProteinMPNNOracle(device=cfg.oracle.proteinmpnn_device)
    pam_oracle = PAMActivityOracle(device=cfg.oracle.pam_device, checkpoint_path=cfg.oracle.pam_checkpoint)
    ref_db = ReferenceCas9DB.from_fasta(cfg.oracle.reference_db_path) if cfg.oracle.reference_db_path else None

    scorer = CompositeScorer(esmfold=esmfold, proteinmpnn=proteinmpnn, pam_oracle=pam_oracle, reference_db=ref_db)

    # --- Initialize RL components ---
    grpo = GRPO(policy=policy, ref_policy=ref_policy, config=cfg.rl, device=device)
    diversity_mon = DiversityMonitor(config=cfg.rl.diversity)
    controller = AgenticController(max_retries=cfg.generation.max_retries)

    # Track best candidates
    best_candidates: list[tuple[str, float]] = []

    def generate_fn(batch_size: int) -> list[str]:
        temp = cfg.generation.temperature + diversity_mon.temperature_bonus
        backbones = policy.generate_backbones(
            batch_size=batch_size,
            seq_len=cfg.generation.target_length,
            temperature=temp,
            device=device,
        )
        bb_tensor = torch.tensor(np.stack(backbones), dtype=torch.float32, device=device)
        return policy.generate_sequences(bb_tensor, temperature=temp)

    def score_fn(sequences: list[str]) -> list[float]:
        results = scorer.score_batch(sequences)
        return [r.composite_score for r in results]

    def trunk_repr_fn(tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.to(device)
        noise = torch.zeros(tokens.shape[0], 1, device=device)
        h, _, _ = policy.encode(tokens, noise, task_id=1)
        return h

    def tokenize_fn(sequences: list[str]) -> torch.Tensor:
        return torch.tensor(
            [[AA_VOCAB.index(c) if c in AA_VOCAB else 20 for c in seq] for seq in sequences],
            dtype=torch.long,
        )

    def checkpoint_fn(iteration: int) -> None:
        path = ckpt_dir / f"policy_iter_{iteration:04d}.pt"
        torch.save(policy.state_dict(), path)
        logger.info("Saved checkpoint: %s", path)

    def diversity_checker() -> dict:
        if not hasattr(generate_fn, "_last_seqs"):
            return {"diversity": 0.0, "mode_collapse": False}
        return diversity_mon.check(generate_fn._last_seqs)

    # --- Run optimization ---
    logger.info(
        "Starting RL optimization: %d iterations, batch_size=%d",
        cfg.rl.max_iterations,
        cfg.rl.batch_size,
    )

    history = grpo.optimize(
        generate_fn=generate_fn,
        score_fn=score_fn,
        trunk_repr_fn=trunk_repr_fn,
        tokenize_fn=tokenize_fn,
        diversity_checker=lambda: diversity_mon.check(generate_fn(min(16, cfg.rl.batch_size))),
        agentic_controller=controller,
        slogger=slog,
        batch_size=cfg.rl.batch_size,
        max_iterations=cfg.rl.max_iterations,
        checkpoint_fn=checkpoint_fn,
    )

    # --- Save outputs ---
    write_scores_csv(history, out_dir / "metrics.csv")
    write_json(
        {"run_id": run_id, "iterations": len(history), "git_hash": git_hash()},
        out_dir / "run_metadata.json",
    )

    # Final checkpoint
    torch.save(policy.state_dict(), ckpt_dir / "policy_final.pt")

    run_rec.finish()
    slog.log_run(run_rec)
    logger.info("Optimization complete: %d iterations, output at %s", len(history), out_dir)
