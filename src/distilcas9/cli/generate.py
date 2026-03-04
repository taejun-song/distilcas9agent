"""Generate subcommand: backbone generation + validation (US1), sequence design (US2).

End-to-end pipeline:
  DesignRequest → backbone generation → ESMFold validation → novelty check → ranked output
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from distilcas9.data.formats import write_fasta, write_json, write_pdb_backbone, write_scores_csv
from distilcas9.data.reference_db import ReferenceCas9DB
from distilcas9.models.student_agent import StudentAgent
from distilcas9.oracles.composite import CompositeScorer
from distilcas9.oracles.esmfold import ESMFoldOracle
from distilcas9.oracles.pam_activity import PAMActivityOracle
from distilcas9.oracles.proteinmpnn import ProteinMPNNOracle
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.generate")


def run_generate(cfg: PipelineConfig, checkpoint_path: str | None = None) -> None:
    """Execute the generation pipeline (US1: backbone + validation).

    1. Load student model
    2. Generate backbone structures
    3. Run ESMFold validation (pLDDT > 80)
    4. Compute Hamming novelty vs reference DB
    5. Rank by composite score
    6. Output PDB files + scores.csv + run_metadata.json
    """
    run_id = f"gen_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    bb_dir = out_dir / "backbones"
    bb_dir.mkdir(exist_ok=True)

    # Structured logging
    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="generate",
        config={"generation": {
            "target_length": cfg.generation.target_length,
            "batch_size": cfg.generation.batch_size,
            "temperature": cfg.generation.temperature,
            "pam_preferences": cfg.generation.pam_preferences,
            "seed": cfg.generation.seed,
        }},
        seed=cfg.generation.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    # --- Load model ---
    logger.info("Loading student model...")
    model = StudentAgent()
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location=cfg.generation.device)
        model.load_state_dict(state, strict=False)
        logger.info("Loaded checkpoint from %s", checkpoint_path)

    # --- Generate backbones ---
    logger.info(
        "Generating %d backbones (L=%d, T=%.2f)...",
        cfg.generation.batch_size,
        cfg.generation.target_length,
        cfg.generation.temperature,
    )
    backbones = model.generate_backbones(
        batch_size=cfg.generation.batch_size,
        seq_len=cfg.generation.target_length,
        temperature=cfg.generation.temperature,
        device=cfg.generation.device,
        seed=cfg.generation.seed,
    )

    # Save PDB files
    for i, bb in enumerate(backbones):
        pdb_path = bb_dir / f"backbone_{i:04d}.pdb"
        write_pdb_backbone(bb, pdb_path)

    # --- Validation (ESMFold + novelty) ---
    logger.info("Initializing oracles for validation...")
    esmfold = ESMFoldOracle(device=cfg.oracle.esmfold_device)
    proteinmpnn = ProteinMPNNOracle(device=cfg.oracle.proteinmpnn_device)
    pam_oracle = PAMActivityOracle(
        device=cfg.oracle.pam_device,
        checkpoint_path=cfg.oracle.pam_checkpoint,
    )

    ref_db = None
    if cfg.oracle.reference_db_path:
        ref_db = ReferenceCas9DB.from_fasta(cfg.oracle.reference_db_path)

    scorer = CompositeScorer(
        esmfold=esmfold,
        proteinmpnn=proteinmpnn,
        pam_oracle=pam_oracle,
        reference_db=ref_db,
    )

    # --- Sequence Design (US2) ---
    logger.info("Designing sequences via inverse folding...")
    seq_dir = out_dir / "sequences"
    seq_dir.mkdir(exist_ok=True)

    backbone_tensor = torch.tensor(
        np.stack(backbones), dtype=torch.float32, device=cfg.generation.device
    )
    sequences = model.generate_sequences(
        backbone_tensor,
        temperature=cfg.generation.temperature,
        method="inverse_folding",
    )

    # Save FASTA
    fasta_records = [
        (f"candidate_{i:04d}", seq) for i, seq in enumerate(sequences)
    ]
    write_fasta(fasta_records, seq_dir / "candidates.fasta")

    # --- Full composite scoring ---
    logger.info("Running composite scoring on %d candidates...", len(sequences))
    composite_results = scorer.score_batch(
        sequences,
        backbone_coords_list=[np.array(bb) for bb in backbones],
    )

    # Build score records
    score_records = []
    for i, (seq, cr) in enumerate(zip(sequences, composite_results)):
        score_records.append({
            "candidate_id": f"candidate_{i:04d}",
            "composite_score": cr.composite_score,
            "functional_score": cr.functional_score,
            "structural_score": cr.structural_score,
            "novelty_score": cr.novelty_score,
            "plddt": cr.plddt,
            "hamming_distance": cr.hamming_distance,
            "cleavage_activity": cr.cleavage_activity,
            "pam_compatibility": cr.pam_compatibility,
            "best_pam": cr.best_pam,
            "designability": cr.designability,
            "passes_plddt": cr.passes_plddt,
            "passes_novelty": cr.passes_novelty,
            "pdb_path": f"backbones/backbone_{i:04d}.pdb",
        })

    # Sort by composite score
    score_records.sort(key=lambda r: r["composite_score"], reverse=True)

    # Write outputs
    write_scores_csv(score_records, out_dir / "scores.csv")
    write_json(
        {
            "run_id": run_id,
            "command": "generate",
            "config": {
                "target_length": cfg.generation.target_length,
                "batch_size": cfg.generation.batch_size,
                "temperature": cfg.generation.temperature,
                "pam_preferences": cfg.generation.pam_preferences,
                "seed": cfg.generation.seed,
                "device": cfg.generation.device,
            },
            "git_hash": git_hash(),
            "num_backbones": len(backbones),
            "output_dir": str(out_dir),
        },
        out_dir / "run_metadata.json",
    )

    run_rec.finish()
    slog.log_run(run_rec)

    logger.info(
        "Generation complete: %d backbones saved to %s",
        len(backbones),
        out_dir,
    )
