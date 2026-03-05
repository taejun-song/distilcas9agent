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
from typing import Iterator

import torch

from distilcas9.data.af3_dataset import AF3Dataset
from distilcas9.data.formats import write_json
from distilcas9.data.loaders import CRISPRAtlasDataset
from distilcas9.distillation.progressive import ProgressiveDistiller
from distilcas9.distillation.sid import SiDDistiller
from distilcas9.distillation.logit_kl import SequenceDistiller, InverseFoldingDistiller
from distilcas9.distillation.trainer import MultiTaskDistillationTrainer
from distilcas9.models.student_agent import StudentAgent, AA_VOCAB
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.distill")


def _make_data_iterator(
    data_dir: str | None,
    batch_size: int,
    seq_len: int,
    device: str,
    include_coords: bool = False,
) -> Iterator:
    """Create a data iterator from CRISPR-Cas Atlas or synthetic fallback.

    If data_dir is provided and contains FASTA files, tokenizes real
    Cas9 sequences. Otherwise falls back to synthetic random tokens.
    """
    records = []
    if data_dir and Path(data_dir).exists():
        try:
            atlas = CRISPRAtlasDataset(data_dir)
            records = atlas.filter_by_length(min_len=100, max_len=seq_len + 200)
            logger.info("Using %d Atlas sequences for distillation training", len(records))
        except Exception as e:
            logger.warning("Could not load Atlas data from %s: %s", data_dir, e)

    def _tokenize(seq: str, length: int) -> list[int]:
        tokens = [AA_VOCAB.index(c) if c in AA_VOCAB else 20 for c in seq[:length]]
        # Pad or truncate
        if len(tokens) < length:
            tokens.extend([21] * (length - len(tokens)))  # padding token
        return tokens[:length]

    dev = torch.device(device)
    idx = 0
    while True:
        if records:
            batch_tokens = []
            for _ in range(batch_size):
                rec = records[idx % len(records)]
                batch_tokens.append(_tokenize(rec.sequence, seq_len))
                idx += 1
            tokens = torch.tensor(batch_tokens, dtype=torch.long, device=dev)
        else:
            tokens = torch.randint(0, 20, (batch_size, seq_len), device=dev)

        if include_coords:
            coords = torch.randn(batch_size, seq_len, 4, 3, device=dev)
            yield (tokens, coords, None)
        else:
            yield (tokens, None, None)


def _make_af3_data_iterator(
    data_dir: str | None,
    batch_size: int,
    seq_len: int,
    device: str,
) -> Iterator:
    """Create a data iterator from AF3 structure predictions.

    Yields ``(tokens, target_coords, target_plddt, mask)`` tuples.
    AF3 sequences (~620 residues) are randomly cropped to ``seq_len``.
    Falls back to synthetic data if no AF3 data is found.
    """
    import numpy as np

    dataset: AF3Dataset | None = None
    if data_dir and Path(data_dir).exists():
        try:
            dataset = AF3Dataset(data_dir)
            if len(dataset) > 0:
                logger.info(
                    "Using %d AF3 entries for structure distillation", len(dataset),
                )
            else:
                dataset = None
        except Exception as e:
            logger.warning("Could not load AF3 data from %s: %s", data_dir, e)

    dev = torch.device(device)
    idx = 0

    while True:
        batch_tokens = []
        batch_coords = []
        batch_plddt = []
        batch_mask = []

        for _ in range(batch_size):
            if dataset and len(dataset) > 0:
                rec = dataset[idx % len(dataset)]
                idx += 1
                seq = rec.sequence
                coords = rec.backbone_coords  # (L_full, 4, 3)
                plddt = rec.per_residue_plddt  # (L_full,)
                L_full = coords.shape[0]

                # Random window crop
                if L_full > seq_len:
                    start = np.random.randint(0, L_full - seq_len)
                    coords = coords[start : start + seq_len]
                    plddt = plddt[start : start + seq_len]
                    seq = seq[start : start + seq_len] if len(seq) >= start + seq_len else seq
                    L_crop = seq_len
                else:
                    L_crop = L_full

                # Tokenize
                toks = [AA_VOCAB.index(c) if c in AA_VOCAB else 20 for c in seq[:L_crop]]
                # Pad if needed
                pad_len = seq_len - L_crop
                if pad_len > 0:
                    toks.extend([21] * pad_len)
                    coords = np.pad(coords, ((0, pad_len), (0, 0), (0, 0)))
                    plddt = np.pad(plddt, (0, pad_len))

                mask = [True] * L_crop + [False] * pad_len
            else:
                # Synthetic fallback
                toks = np.random.randint(0, 20, size=seq_len).tolist()
                coords = np.random.randn(seq_len, 4, 3).astype(np.float32)
                plddt = np.random.uniform(40, 95, size=seq_len).astype(np.float32)
                mask = [True] * seq_len

            batch_tokens.append(toks[:seq_len])
            batch_coords.append(coords[:seq_len])
            batch_plddt.append(plddt[:seq_len])
            batch_mask.append(mask[:seq_len])

        yield (
            torch.tensor(batch_tokens, dtype=torch.long, device=dev),
            torch.tensor(np.stack(batch_coords), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(batch_plddt), dtype=torch.float32, device=dev),
            torch.tensor(batch_mask, dtype=torch.bool, device=dev),
        )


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
    data_dir: str | None = None,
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

    # Enable gradient checkpointing on trunk to reduce memory ~40%
    if hasattr(student, "trunk"):
        for block in student.trunk:
            block.use_checkpoint = True

    teacher_struct = _load_teacher(teacher_struct_path, device)
    teacher_seq = _load_teacher(teacher_seq_path, device)
    teacher_if = _load_teacher(teacher_if_path, device)

    # --- Select strategy ---
    history: list[dict] = []
    # Training seq_len: cap at 256 to keep O(L²) pair memory tractable
    train_seq_len = min(256, cfg.generation.target_length)

    if strategy == "progressive":
        logger.info("Running progressive distillation only")
        distiller = ProgressiveDistiller(
            student=student, config=cfg.distillation.sid, device=device,
        )
        history = distiller.distill(
            steps_per_stage=cfg.distillation.sid.total_training_steps
            // max(len(cfg.distillation.sid.progressive_steps) - 1, 1),
            lr=cfg.distillation.sid.learning_rate,
            seq_len=train_seq_len,
            batch_size=cfg.distillation.batch_size,
        )

    elif strategy == "sid":
        logger.info("Running SiD distillation only")
        distiller = SiDDistiller(
            student=student, config=cfg.distillation.sid, device=device,
        )
        history = distiller.distill(
            total_steps=cfg.distillation.sid.total_training_steps,
            seq_len=train_seq_len,
            batch_size=cfg.distillation.batch_size,
        )

    elif strategy == "logit_kl":
        logger.info("Running KL logit distillation (sequence + inverse folding)")

        # Sequence head
        seq_d = SequenceDistiller(
            student=student, teacher=teacher_seq,
            config=cfg.distillation.logit_kl, device=device,
        )

        # Use real Atlas data if available
        atlas_dir = data_dir or str(Path("data") / "crispr_atlas")
        seq_len = min(256, cfg.generation.target_length)

        seq_data = _make_data_iterator(
            atlas_dir, cfg.distillation.batch_size, seq_len,
            device, include_coords=False,
        )
        seq_hist = seq_d.distill(
            data_iter=seq_data,
            total_steps=cfg.distillation.sid.total_training_steps // 2,
        )
        history.extend(seq_hist)

        # Inverse folding head
        if_d = InverseFoldingDistiller(
            student=student, teacher=teacher_if,
            config=cfg.distillation.logit_kl, device=device,
        )

        if_data = _make_data_iterator(
            atlas_dir, cfg.distillation.batch_size, seq_len,
            device, include_coords=True,
        )
        if_hist = if_d.distill(
            data_iter=if_data,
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
            data_dir=data_dir,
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
        # Collect all unique keys across all entries (stages have different metrics)
        all_keys: list[str] = []
        seen: set[str] = set()
        for row in history:
            for k in row.keys():
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in history:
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
