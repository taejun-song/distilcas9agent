"""Evaluate subcommand: score and rank Cas9 candidates through oracle pipeline.

Accepts FASTA input, runs candidates through ESMFold + ProteinMPNN +
PAM-activity oracles, computes composite scores, and outputs ranked
results with full scoring breakdown.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from distilcas9.data.formats import read_fasta, write_fasta, write_json, write_scores_csv
from distilcas9.data.reference_db import ReferenceCas9DB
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

logger = get_logger("cli.evaluate")


def run_evaluate(
    cfg: PipelineConfig,
    sequences_path: str = "",
    oracle_names: list[str] | None = None,
) -> None:
    """Execute the evaluation pipeline (US5).

    1. Load candidate sequences from FASTA
    2. Initialize requested oracles
    3. Run composite scoring
    4. Filter by thresholds (pLDDT > 80, Hamming > 200)
    5. Output ranked results: scores.csv + ranked.fasta + summary.json
    """
    run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="evaluate",
        config={"sequences_path": sequences_path, "oracles": oracle_names},
        seed=cfg.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    oracle_names = oracle_names or ["esmfold", "proteinmpnn", "pam_activity"]

    # --- Load sequences ---
    seq_path = Path(sequences_path)
    if not seq_path.exists():
        logger.error("Sequences file not found: %s", sequences_path)
        raise FileNotFoundError(f"Sequences file not found: {sequences_path}")

    records = read_fasta(seq_path)
    if not records:
        logger.error("No sequences found in %s", sequences_path)
        raise ValueError(f"No sequences found in {sequences_path}")

    headers = [r[0] for r in records]
    sequences = [r[1] for r in records]
    logger.info("Loaded %d candidate sequences from %s", len(sequences), seq_path)

    # --- Initialize oracles ---
    esmfold = None
    proteinmpnn = None
    pam_oracle = None

    if "esmfold" in oracle_names:
        esmfold = ESMFoldOracle(device=cfg.oracle.esmfold_device)
    elif "simplefold" in oracle_names:
        from distilcas9.oracles.simplefold import SimpleFoldOracle
        esmfold = SimpleFoldOracle(device=cfg.oracle.esmfold_device)
    elif "af3" in oracle_names:
        from distilcas9.oracles.simplefold import AF3Oracle
        esmfold = AF3Oracle(device=cfg.oracle.esmfold_device)

    if "proteinmpnn" in oracle_names:
        proteinmpnn = ProteinMPNNOracle(device=cfg.oracle.proteinmpnn_device)

    if "pam_activity" in oracle_names:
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

    # --- Score and rank ---
    logger.info("Running composite evaluation on %d candidates...", len(sequences))
    passing, failing = scorer.rank_candidates(
        sequences,
        plddt_threshold=cfg.rl.reward.plddt_threshold,
        hamming_threshold=int(cfg.rl.reward.hamming_threshold),
    )
    all_results = passing + failing

    logger.info(
        "Evaluation complete: %d passing, %d failing (total %d)",
        len(passing), len(failing), len(all_results),
    )

    # --- Write outputs ---

    # Scores CSV with full breakdown
    score_rows = []
    for i, result in enumerate(all_results):
        score_rows.append({
            "rank": i + 1,
            "composite_score": f"{result.composite_score:.4f}",
            "functional_score": f"{result.functional_score:.4f}",
            "structural_score": f"{result.structural_score:.4f}",
            "novelty_score": f"{result.novelty_score:.4f}",
            "plddt": f"{result.plddt:.1f}",
            "hamming_distance": result.hamming_distance,
            "cleavage_activity": f"{result.cleavage_activity:.4f}",
            "pam_compatibility": f"{result.pam_compatibility:.4f}",
            "best_pam": result.best_pam,
            "designability": f"{result.designability:.4f}",
            "passes_plddt": result.passes_plddt,
            "passes_novelty": result.passes_novelty,
        })
    write_scores_csv(score_rows, out_dir / "scores.csv")

    # Ranked FASTA (passing candidates only)
    if passing:
        ranked_records = []
        for i, result in enumerate(passing):
            # Find the matching sequence
            for seq in sequences:
                test_result = scorer.score(seq)
                if abs(test_result.composite_score - result.composite_score) < 1e-6:
                    ranked_records.append(
                        (f"rank_{i + 1}_score_{result.composite_score:.4f}", seq)
                    )
                    break
        if ranked_records:
            write_fasta(ranked_records, out_dir / "ranked_passing.fasta")

    # Summary JSON
    summary = {
        "run_id": run_id,
        "input_sequences": len(sequences),
        "passing_candidates": len(passing),
        "failing_candidates": len(failing),
        "oracles_used": oracle_names,
        "thresholds": {
            "plddt": cfg.rl.reward.plddt_threshold,
            "hamming": cfg.rl.reward.hamming_threshold,
        },
        "git_hash": git_hash(),
    }
    if passing:
        summary["best_composite_score"] = passing[0].composite_score
        summary["mean_composite_score"] = sum(r.composite_score for r in passing) / len(passing)
        summary["best_plddt"] = max(r.plddt for r in passing)
    if all_results:
        summary["overall_mean_score"] = sum(r.composite_score for r in all_results) / len(all_results)

    write_json(summary, out_dir / "evaluation_summary.json")

    run_rec.finish()
    slog.log_run(run_rec)
    logger.info(
        "Evaluation output at %s: %d passing / %d total candidates",
        out_dir, len(passing), len(all_results),
    )
