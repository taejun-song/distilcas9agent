"""Autonomous end-to-end pipeline: distill → generate → evaluate → RL optimize → loop.

Runs the full design cycle until at least `min_passing` candidates satisfy
all oracle thresholds (pLDDT > threshold, Hamming > threshold, composite
score above target), or `max_iterations` is reached.

Each iteration:
  1. Generate candidates with current student model
  2. Evaluate through oracle pipeline
  3. If enough candidates pass → output results + optional gRNA design → done
  4. Else → run RL optimization round to improve the model → go to 1
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from distilcas9.data.formats import write_fasta, write_json, write_scores_csv
from distilcas9.data.reference_db import ReferenceCas9DB
from distilcas9.models.student_agent import StudentAgent, AA_VOCAB
from distilcas9.oracles.composite import CompositeScorer, CompositeResult
from distilcas9.oracles.esmfold import ESMFoldOracle
from distilcas9.oracles.pam_activity import PAMActivityOracle
from distilcas9.oracles.proteinmpnn import ProteinMPNNOracle
from distilcas9.rl.grpo import GRPO
from distilcas9.rl.diversity import DiversityMonitor
from distilcas9.rl.agentic_controller import AgenticController
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.run")


def _build_scorer(cfg: PipelineConfig) -> CompositeScorer:
    """Initialize all oracles and return a CompositeScorer."""
    esmfold = ESMFoldOracle(device=cfg.oracle.esmfold_device)
    proteinmpnn = ProteinMPNNOracle(device=cfg.oracle.proteinmpnn_device)
    pam_oracle = PAMActivityOracle(
        device=cfg.oracle.pam_device,
        checkpoint_path=cfg.oracle.pam_checkpoint,
    )
    ref_db = None
    if cfg.oracle.reference_db_path:
        ref_db = ReferenceCas9DB.from_fasta(cfg.oracle.reference_db_path)

    return CompositeScorer(
        esmfold=esmfold,
        proteinmpnn=proteinmpnn,
        pam_oracle=pam_oracle,
        reference_db=ref_db,
    )


def _generate_candidates(
    model: StudentAgent,
    cfg: PipelineConfig,
    device: str,
) -> tuple[list[np.ndarray], list[str]]:
    """Generate backbone structures and design sequences."""
    model.eval()
    with torch.no_grad():
        backbones = model.generate_backbones(
            batch_size=cfg.generation.batch_size,
            seq_len=cfg.generation.target_length,
            temperature=cfg.generation.temperature,
            device=device,
            seed=cfg.generation.seed,
        )

        backbone_tensor = torch.tensor(
            np.stack(backbones), dtype=torch.float32, device=device,
        )
        sequences = model.generate_sequences(
            backbone_tensor,
            temperature=cfg.generation.temperature,
            method="inverse_folding",
        )

    return backbones, sequences


def _evaluate_candidates(
    scorer: CompositeScorer,
    sequences: list[str],
    backbones: list[np.ndarray],
    plddt_threshold: float,
    hamming_threshold: int,
    composite_target: float,
) -> tuple[list[CompositeResult], list[CompositeResult], list[str]]:
    """Score candidates and split into passing/failing.

    A candidate passes if:
      - pLDDT > plddt_threshold
      - Hamming distance > hamming_threshold
      - composite_score >= composite_target

    Returns (passing_results, all_results, passing_sequences).
    """
    results = scorer.score_batch(
        sequences,
        backbone_coords_list=[np.array(bb) for bb in backbones],
    )
    results_with_seq = list(zip(results, sequences))
    results_with_seq.sort(key=lambda x: x[0].composite_score, reverse=True)

    passing = []
    passing_seqs = []
    for r, seq in results_with_seq:
        if (
            r.passes_plddt
            and r.passes_novelty
            and r.composite_score >= composite_target
        ):
            passing.append(r)
            passing_seqs.append(seq)

    all_results = [r for r, _ in results_with_seq]
    return passing, all_results, passing_seqs


def _rl_improve(
    model: StudentAgent,
    scorer: CompositeScorer,
    cfg: PipelineConfig,
    device: str,
    rl_steps: int,
) -> dict:
    """Run a round of RL optimization to improve the model."""
    model.train()

    ref_policy = StudentAgent()
    ref_policy.load_state_dict(model.state_dict())
    ref_policy.to(device)
    ref_policy.eval()

    grpo = GRPO(policy=model, ref_policy=ref_policy, config=cfg.rl, device=device)
    diversity_mon = DiversityMonitor(config=cfg.rl.diversity)
    controller = AgenticController(max_retries=cfg.generation.max_retries)

    seq_len = min(256, cfg.generation.target_length)

    def generate_fn(batch_size: int) -> list[str]:
        temp = cfg.generation.temperature + diversity_mon.temperature_bonus
        backbones = model.generate_backbones(
            batch_size=batch_size, seq_len=seq_len,
            temperature=temp, device=device,
        )
        bb_tensor = torch.tensor(np.stack(backbones), dtype=torch.float32, device=device)
        return model.generate_sequences(bb_tensor, temperature=temp)

    # Track proxy oracle state across iterations
    proxy_iter_count = [0]
    proxy_fallback = [False]

    def score_fn(sequences: list[str]) -> list[float]:
        use_proxy = cfg.rl.use_proxy_oracle and not proxy_fallback[0]
        proxy_iter_count[0] += 1

        if use_proxy:
            # Fast proxy scoring via pLDDT head (~0.1s vs ~30s)
            toks = tokenize_fn(sequences).to(device)
            with torch.no_grad():
                pred_plddt = model.predict_plddt(toks)  # (B, L)
            mean_plddt = pred_plddt.mean(dim=-1)  # (B,)

            # Periodically validate against real oracle
            if proxy_iter_count[0] % cfg.rl.proxy_validation_every == 0:
                val_size = min(4, len(sequences))
                val_results = scorer.score_batch(sequences[:val_size])
                real_plddts = [r.plddt for r in val_results]
                proxy_plddts = mean_plddt[:val_size].cpu().tolist()
                drift = sum(
                    abs(r - p) for r, p in zip(real_plddts, proxy_plddts)
                ) / val_size
                if drift > cfg.rl.proxy_drift_threshold:
                    logger.warning(
                        "Proxy drift %.1f > threshold %.1f — falling back to ESMFold",
                        drift, cfg.rl.proxy_drift_threshold,
                    )
                    proxy_fallback[0] = True
                    results = scorer.score_batch(sequences)
                    return [r.composite_score for r in results]
                else:
                    logger.debug("Proxy validation OK: drift=%.1f", drift)

            # Normalize pLDDT to [0, 1] range as proxy composite score
            return (mean_plddt / 100.0).cpu().tolist()

        results = scorer.score_batch(sequences)
        return [r.composite_score for r in results]

    def trunk_repr_fn(tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.to(device)
        noise = torch.zeros(tokens.shape[0], 1, device=device)
        h, _, _ = model.encode(tokens, noise, task_id=1)
        return h

    def tokenize_fn(sequences: list[str]) -> torch.Tensor:
        return torch.tensor(
            [[AA_VOCAB.index(c) if c in AA_VOCAB else 20 for c in seq[:seq_len]] for seq in sequences],
            dtype=torch.long,
        )

    history = grpo.optimize(
        generate_fn=generate_fn,
        score_fn=score_fn,
        trunk_repr_fn=trunk_repr_fn,
        tokenize_fn=tokenize_fn,
        diversity_checker=lambda: diversity_mon.check(generate_fn(min(8, cfg.rl.batch_size))),
        agentic_controller=controller,
        batch_size=min(32, cfg.rl.batch_size),
        max_iterations=rl_steps,
    )

    # Return summary metrics from last entry
    if history:
        return history[-1]
    return {"mean_reward": 0.0}


def run_pipeline(
    cfg: PipelineConfig,
    checkpoint_path: str | None = None,
    max_iterations: int = 10,
    min_passing: int = 1,
    composite_target: float = 0.5,
    rl_steps_per_iter: int = 10,
    data_dir: str | None = None,
    skip_distill: bool = False,
    design_grna: bool = False,
    target_genome: str = "hg38",
    target_region: str | None = None,
) -> None:
    """Run the full autonomous pipeline.

    Loop: generate → evaluate → if passing → done, else → RL optimize → repeat.

    Args:
        cfg: pipeline configuration.
        checkpoint_path: pre-trained student checkpoint (skips distillation).
        max_iterations: maximum generate/evaluate/optimize cycles.
        min_passing: minimum passing candidates to declare success.
        composite_target: minimum composite score for a candidate to pass.
        rl_steps_per_iter: RL optimization steps per iteration.
        data_dir: CRISPR-Cas Atlas data directory for distillation.
        skip_distill: skip distillation even without checkpoint.
        design_grna: run gRNA co-design on final passing candidates.
        target_genome: genome for gRNA design.
        target_region: genomic region for gRNA design.
    """
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="run",
        config={
            "max_iterations": max_iterations,
            "min_passing": min_passing,
            "composite_target": composite_target,
            "rl_steps_per_iter": rl_steps_per_iter,
        },
        seed=cfg.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    device = cfg.generation.device or "cuda:0"
    torch.manual_seed(cfg.seed)

    # --- Step 0: Distill or load model ---
    model = StudentAgent()

    if checkpoint_path and Path(checkpoint_path).exists():
        logger.info("Loading checkpoint: %s", checkpoint_path)
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state, strict=False)
    elif not skip_distill:
        logger.info("No checkpoint — running distillation first")
        from distilcas9.cli.distill import run_distill
        cfg.output_dir = str(ckpt_dir / "distill")
        run_distill(
            cfg,
            strategy="joint",
            data_dir=data_dir or str(Path("data") / "crispr_atlas"),
        )
        # Load the freshly distilled checkpoint
        distill_ckpts = sorted(ckpt_dir.glob("distill/*/checkpoints/student_final.pt"))
        if distill_ckpts:
            state = torch.load(str(distill_ckpts[-1]), map_location=device)
            model.load_state_dict(state, strict=False)
            logger.info("Loaded distilled student from %s", distill_ckpts[-1])

    model.to(device)

    # Enable gradient checkpointing for RL training
    for block in model.trunk:
        block.use_checkpoint = True

    # --- Step 1: Initialize oracles ---
    logger.info("Initializing oracle pipeline...")
    scorer = _build_scorer(cfg)

    plddt_thresh = cfg.rl.reward.plddt_threshold
    hamming_thresh = int(cfg.rl.reward.hamming_threshold)

    # --- Step 2: Main loop ---
    best_passing: list[CompositeResult] = []
    best_sequences: list[str] = []
    iteration_history: list[dict] = []

    for iteration in range(1, max_iterations + 1):
        logger.info(
            "=== Iteration %d/%d ===", iteration, max_iterations,
        )

        # Generate
        logger.info("Generating %d candidates...", cfg.generation.batch_size)
        backbones, sequences = _generate_candidates(model, cfg, device)
        logger.info("Generated %d sequences", len(sequences))

        # Evaluate
        logger.info("Evaluating candidates...")
        passing, all_results, passing_seqs = _evaluate_candidates(
            scorer, sequences, backbones,
            plddt_thresh, hamming_thresh, composite_target,
        )

        # Record iteration metrics
        best_score = all_results[0].composite_score if all_results else 0.0
        mean_score = (
            sum(r.composite_score for r in all_results) / len(all_results)
            if all_results else 0.0
        )
        best_plddt = max((r.plddt for r in all_results), default=0.0)

        iter_metrics = {
            "iteration": iteration,
            "num_candidates": len(sequences),
            "num_passing": len(passing),
            "best_composite": best_score,
            "mean_composite": mean_score,
            "best_plddt": best_plddt,
        }
        iteration_history.append(iter_metrics)

        logger.info(
            "Iteration %d: %d/%d passing | best=%.4f mean=%.4f pLDDT=%.1f",
            iteration, len(passing), len(sequences),
            best_score, mean_score, best_plddt,
        )

        # Save iteration checkpoint
        torch.save(model.state_dict(), ckpt_dir / f"student_iter_{iteration:03d}.pt")

        # Save iteration results
        iter_dir = out_dir / f"iteration_{iteration:03d}"
        iter_dir.mkdir(exist_ok=True)
        score_rows = []
        for i, r in enumerate(all_results):
            score_rows.append({
                "rank": i + 1,
                "composite_score": f"{r.composite_score:.4f}",
                "plddt": f"{r.plddt:.1f}",
                "hamming_distance": r.hamming_distance,
                "cleavage_activity": f"{r.cleavage_activity:.4f}",
                "pam_compatibility": f"{r.pam_compatibility:.4f}",
                "passes_plddt": r.passes_plddt,
                "passes_novelty": r.passes_novelty,
            })
        write_scores_csv(score_rows, iter_dir / "scores.csv")
        if passing_seqs:
            fasta_records = [
                (f"passing_{i:04d}_score_{r.composite_score:.4f}", seq)
                for i, (r, seq) in enumerate(zip(passing, passing_seqs))
            ]
            write_fasta(fasta_records, iter_dir / "passing.fasta")

        # Check success condition
        if len(passing) >= min_passing:
            logger.info(
                "SUCCESS: %d candidates meet all thresholds at iteration %d",
                len(passing), iteration,
            )
            best_passing = passing
            best_sequences = passing_seqs
            break

        # RL optimization to improve model
        if iteration < max_iterations:
            logger.info(
                "Insufficient passing candidates — running %d RL steps...",
                rl_steps_per_iter,
            )
            rl_metrics = _rl_improve(
                model, scorer, cfg, device, rl_steps_per_iter,
            )
            iter_metrics["rl_reward_mean"] = rl_metrics.get("mean_reward", 0.0)
            logger.info("RL optimization complete: %s", rl_metrics)
    else:
        # Max iterations reached — take the best we have
        logger.warning(
            "Max iterations (%d) reached. Taking best available candidates.",
            max_iterations,
        )
        # Collect best from all iterations
        for ih in iteration_history:
            if ih["num_passing"] > 0:
                best_passing = passing
                best_sequences = passing_seqs
                break

    # --- Step 3: Final output ---
    if best_sequences:
        fasta_records = [
            (f"final_{i:04d}_score_{r.composite_score:.4f}", seq)
            for i, (r, seq) in enumerate(zip(best_passing, best_sequences))
        ]
        write_fasta(fasta_records, out_dir / "final_passing.fasta")

    # Summary
    summary = {
        "run_id": run_id,
        "total_iterations": len(iteration_history),
        "final_passing": len(best_passing),
        "thresholds": {
            "plddt": plddt_thresh,
            "hamming": hamming_thresh,
            "composite_target": composite_target,
        },
        "iteration_history": iteration_history,
        "git_hash": git_hash(),
    }
    if best_passing:
        summary["best_composite_score"] = best_passing[0].composite_score
        summary["best_plddt"] = max(r.plddt for r in best_passing)
    write_json(summary, out_dir / "run_summary.json")

    # --- Step 4: Optional gRNA design ---
    if design_grna and best_sequences:
        logger.info("Designing guide RNAs for %d passing candidates...", len(best_sequences))
        from distilcas9.cli.grna import run_grna
        cfg.output_dir = str(out_dir / "grna")

        # Write passing sequences to temp FASTA for gRNA design
        grna_input = out_dir / "final_passing.fasta"
        run_grna(
            cfg,
            cas9_path=str(grna_input),
            genome=target_genome,
            region=target_region,
            top_k=5,
        )

    run_rec.finish()
    slog.log_run(run_rec)

    logger.info(
        "Pipeline complete: %d iterations, %d passing candidates, output at %s",
        len(iteration_history), len(best_passing), out_dir,
    )
