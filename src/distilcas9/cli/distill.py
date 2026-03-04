"""Distill subcommand: teacher model distillation into unified student agent.

Strategies:
  - progressive: halve diffusion steps iteratively (50→25→12→4)
  - sid: Score Identity Distillation for single-step generation
  - logit_kl: KL logit distillation for sequence + inverse folding heads
  - joint: staged distillation (structure → IF → sequence → joint)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

from distilcas9.data.formats import write_json
from distilcas9.distillation.progressive import ProgressiveDistiller
from distilcas9.distillation.sid import SiDDistiller
from distilcas9.distillation.logit_kl import SequenceDistiller, InverseFoldingDistiller
from distilcas9.distillation.trainer import MultiTaskDistillationTrainer
from distilcas9.models.student_agent import StudentAgent
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.distill")


def _load_teacher(path: str | None, device: str) -> torch.nn.Module | None:
    """Load a teacher model checkpoint.

    Returns None if no path provided (sub-distillers handle this
    gracefully with synthetic targets).
    """
    if not path:
        return None

    p = Path(path)
    if not p.exists():
        logger.warning("Teacher checkpoint not found: %s", path)
        return None

    logger.info("Loading teacher from %s", path)
    state = torch.load(path, map_location=device)

    # Attempt to load as a StudentAgent (same architecture)
    model = StudentAgent()
    try:
        model.load_state_dict(state, strict=False)
    except Exception:
        logger.warning("Could not load teacher as StudentAgent, returning raw state")
        return None

    model.to(device)
    model.eval()
    return model


def run_distill(
    cfg: PipelineConfig,
    teacher_struct_path: str | None = None,
    teacher_seq_path: str | None = None,
    teacher_if_path: str | None = None,
    strategy: str = "joint",
) -> None:
    """Execute the distillation pipeline.

    1. Load or initialize student model
    2. Load teacher models (optional — synthetic targets used if absent)
    3. Run selected distillation strategy
    4. Benchmark student vs teacher
    5. Save student checkpoint + benchmark report
    """
    run_id = f"distill_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="distill",
        config={
            "strategy": strategy,
            "sid": {
                "total_steps": cfg.distillation.sid.total_training_steps,
                "progressive_steps": cfg.distillation.sid.progressive_steps,
            },
            "logit_kl": {
                "temperature": cfg.distillation.logit_kl.temperature,
            },
        },
        seed=cfg.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    device = cfg.distillation.device
    torch.manual_seed(cfg.seed)

    # --- Load models ---
    logger.info("Initializing student model")
    student = StudentAgent()
    student.to(device)

    teacher_struct = _load_teacher(teacher_struct_path, device)
    teacher_seq = _load_teacher(teacher_seq_path, device)
    teacher_if = _load_teacher(teacher_if_path, device)

    # --- Select strategy ---
    history: list[dict] = []

    if strategy == "progressive":
        logger.info("Running progressive distillation only")
        distiller = ProgressiveDistiller(
            student=student, config=cfg.distillation.sid, device=device,
        )
        history = distiller.distill(
            steps_per_stage=cfg.distillation.sid.total_training_steps
            // max(len(cfg.distillation.sid.progressive_steps) - 1, 1),
            lr=cfg.distillation.sid.learning_rate,
            batch_size=cfg.distillation.batch_size,
        )

    elif strategy == "sid":
        logger.info("Running SiD distillation only")
        distiller = SiDDistiller(
            student=student, config=cfg.distillation.sid, device=device,
        )
        history = distiller.distill(
            total_steps=cfg.distillation.sid.total_training_steps,
            batch_size=cfg.distillation.batch_size,
        )

    elif strategy == "logit_kl":
        logger.info("Running KL logit distillation (sequence + inverse folding)")

        # Sequence head
        seq_d = SequenceDistiller(
            student=student, teacher=teacher_seq,
            config=cfg.distillation.logit_kl, device=device,
        )

        def _seq_gen():
            while True:
                t = torch.randint(
                    0, 20, (cfg.distillation.batch_size, 128), device=device,
                )
                yield (t, None, None)

        seq_hist = seq_d.distill(
            data_iter=_seq_gen(),
            total_steps=cfg.distillation.sid.total_training_steps // 2,
        )
        history.extend(seq_hist)

        # Inverse folding head
        if_d = InverseFoldingDistiller(
            student=student, teacher=teacher_if,
            config=cfg.distillation.logit_kl, device=device,
        )

        def _if_gen():
            while True:
                t = torch.randint(
                    0, 20, (cfg.distillation.batch_size, 128), device=device,
                )
                c = torch.randn(
                    cfg.distillation.batch_size, 128, 4, 3, device=device,
                )
                yield (t, c, None)

        if_hist = if_d.distill(
            data_iter=_if_gen(),
            total_steps=cfg.distillation.sid.total_training_steps // 2,
        )
        history.extend(if_hist)

    elif strategy == "joint":
        logger.info("Running staged joint distillation")
        trainer = MultiTaskDistillationTrainer(
            student=student,
            config=cfg.distillation,
            teacher_struct=teacher_struct,
            teacher_seq=teacher_seq,
            teacher_if=teacher_if,
            device=device,
        )
        total_steps = cfg.distillation.sid.total_training_steps
        steps_per_stage = total_steps // max(len(cfg.distillation.staged_order), 1)

        history = trainer.train_staged(
            steps_per_stage=steps_per_stage,
            progressive_steps=min(2000, steps_per_stage),
            seq_len=min(256, cfg.generation.target_length),
            batch_size=cfg.distillation.batch_size,
            checkpoint_dir=ckpt_dir,
        )

        # Benchmark
        logger.info("Running distillation benchmark...")
        bench = trainer.benchmark(num_samples=16, seq_len=128)
        write_json(bench.to_dict(), out_dir / "benchmark.json")
        logger.info(
            "Benchmark: speedup=%.1fx quality_gap=%.1f pLDDT=%.1f",
            bench.speedup, bench.quality_gap, bench.student_plddt_mean,
        )

    else:
        raise ValueError(f"Unknown distillation strategy: {strategy}")

    # --- Save outputs ---
    torch.save(student.state_dict(), ckpt_dir / "student_final.pt")

    # Save training history
    write_json(
        {
            "run_id": run_id,
            "strategy": strategy,
            "total_entries": len(history),
            "git_hash": git_hash(),
        },
        out_dir / "run_metadata.json",
    )

    # Save loss history
    if history:
        import csv

        csv_path = out_dir / "training_history.csv"
        keys = history[0].keys()
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in history:
                # Convert non-serializable values
                clean = {}
                for k, v in row.items():
                    if isinstance(v, (list, tuple)):
                        clean[k] = str(v)
                    else:
                        clean[k] = v
                writer.writerow(clean)

    run_rec.finish()
    slog.log_run(run_rec)
    logger.info(
        "Distillation complete: strategy=%s, %d history entries, output at %s",
        strategy, len(history), out_dir,
    )
