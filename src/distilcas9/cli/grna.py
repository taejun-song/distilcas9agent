"""gRNA co-design subcommand: design guide RNAs for novel Cas9 candidates.

Pipeline:
  1. Load Cas9 candidate sequences from FASTA
  2. For each candidate:
     a. Analyze PAM compatibility
     b. Find target sites in provided genomic sequence
     c. Design and score gRNAs
     d. Check Cas9-scaffold compatibility
  3. Output ranked gRNA designs per candidate
"""

from __future__ import annotations

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path

from distilcas9.data.formats import read_fasta, write_fasta, write_json
from distilcas9.grna.compatibility import CompatibilityAnalyzer
from distilcas9.grna.designer import GRNADesigner
from distilcas9.grna.scorer import GRNAScorer
from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import (
    RunRecord,
    StructuredLogger,
    get_logger,
    git_hash,
)

logger = get_logger("cli.grna")


def run_grna(
    cfg: PipelineConfig,
    cas9_path: str = "",
    genome: str = "hg38",
    region: str | None = None,
    top_k: int = 5,
) -> None:
    """Execute the gRNA co-design pipeline (FR-016).

    1. Load Cas9 candidate sequences
    2. Load or generate target genomic sequence
    3. Design gRNAs per candidate with scoring
    4. Check compatibility and output results
    """
    run_id = f"grna_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = Path(cfg.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    slog = StructuredLogger(out_dir / "logs", run_id)
    run_rec = RunRecord(
        run_id=run_id,
        command="grna",
        config={
            "cas9_path": cas9_path,
            "genome": genome,
            "region": region,
            "top_k": top_k,
        },
        seed=cfg.seed,
        git_hash=git_hash(),
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    slog.log_run(run_rec)

    # --- Load Cas9 candidates ---
    cas9_file = Path(cas9_path)
    if not cas9_file.exists():
        raise FileNotFoundError(f"Cas9 FASTA not found: {cas9_path}")

    cas9_records = read_fasta(cas9_file)
    if not cas9_records:
        raise ValueError(f"No sequences found in {cas9_path}")

    logger.info("Loaded %d Cas9 candidates from %s", len(cas9_records), cas9_path)

    # --- Load or create target sequence ---
    target_seq = _load_target_sequence(genome, region)

    # --- Design gRNAs ---
    designer = GRNADesigner()
    scorer = GRNAScorer()
    compat_analyzer = CompatibilityAnalyzer()

    all_results = []
    all_grna_records = []

    for header, cas9_seq in cas9_records:
        cas9_id = header.split()[0] if header else f"cas9_{len(all_results)}"
        logger.info("Designing gRNAs for %s (%d aa)", cas9_id, len(cas9_seq))

        # Determine PAM from config or default
        pam = cfg.generation.pam_preferences[0] if cfg.generation.pam_preferences else "NGG"

        # Design gRNAs
        design_result = designer.design_for_cas9(
            cas9_id=cas9_id,
            cas9_sequence=cas9_seq,
            target_sequence=target_seq,
            pam=pam,
            top_k=top_k,
        )

        # Score with full scorer
        if design_result.grnas:
            scored = scorer.rank(design_result.grnas)
            for grna, score_result in scored:
                grna.on_target_score = score_result.on_target_score
                grna.off_target_score = score_result.off_target_score

        # Compatibility check
        compat = compat_analyzer.analyze(
            cas9_id=cas9_id,
            cas9_sequence=cas9_seq,
        )

        result = {
            "cas9_id": cas9_id,
            "cas9_length": len(cas9_seq),
            "pam": pam,
            "design": design_result.to_dict(),
            "compatibility": compat.to_dict(),
        }
        all_results.append(result)

        # Collect gRNA sequences for FASTA output
        for i, grna in enumerate(design_result.grnas):
            grna_header = (
                f"{cas9_id}_grna_{i + 1} "
                f"on_target={grna.on_target_score:.3f} "
                f"gc={grna.gc_content:.2f} "
                f"mfe={grna.mfe:.1f}"
            )
            all_grna_records.append((grna_header, grna.full_sequence))

    # --- Write outputs ---

    # gRNA FASTA
    if all_grna_records:
        write_fasta(all_grna_records, out_dir / "grna_designs.fasta")

    # Per-candidate JSON
    write_json(all_results, out_dir / "grna_results.json")

    # Summary CSV
    _write_grna_csv(all_results, out_dir / "grna_summary.csv")

    # Run metadata
    write_json(
        {
            "run_id": run_id,
            "cas9_candidates": len(cas9_records),
            "total_grnas_designed": sum(
                r["design"]["grnas_designed"] for r in all_results
            ),
            "genome": genome,
            "region": region,
            "top_k": top_k,
            "git_hash": git_hash(),
        },
        out_dir / "run_metadata.json",
    )

    run_rec.finish()
    slog.log_run(run_rec)

    total_grnas = sum(r["design"]["grnas_designed"] for r in all_results)
    logger.info(
        "gRNA co-design complete: %d candidates, %d gRNAs total, output at %s",
        len(cas9_records), total_grnas, out_dir,
    )


def _load_target_sequence(genome: str, region: str | None) -> str:
    """Load target genomic sequence.

    For now, generates a synthetic target sequence for testing.
    In production, would fetch from a genome database or FASTA file.
    """
    if Path(genome).exists():
        # Treat as a FASTA file path
        records = read_fasta(Path(genome))
        if records:
            if region:
                # Parse region like "chr1:1000-2000"
                parts = region.replace(":", "-").split("-")
                if len(parts) >= 3:
                    start = int(parts[1])
                    end = int(parts[2])
                    seq = records[0][1]
                    return seq[start:end]
            return records[0][1]

    # Generate synthetic target for testing
    import random
    random.seed(42)
    bases = "ACGT"
    # Include some NGG PAM sites
    seq_parts = []
    for _ in range(50):
        spacer = "".join(random.choice(bases) for _ in range(20))
        pam = random.choice(["AGG", "TGG", "CGG", "GGG"])
        flank = "".join(random.choice(bases) for _ in range(10))
        seq_parts.append(spacer + pam + flank)
    return "".join(seq_parts)


def _write_grna_csv(
    results: list[dict],
    path: Path,
) -> None:
    """Write summary CSV of gRNA designs."""
    rows = []
    for r in results:
        cas9_id = r["cas9_id"]
        compat_score = r["compatibility"]["total_score"]
        for grna in r["design"].get("top_grnas", []):
            rows.append({
                "cas9_id": cas9_id,
                "spacer": grna.get("spacer", ""),
                "gc_content": grna.get("gc_content", ""),
                "on_target_score": grna.get("on_target_score", ""),
                "off_target_score": grna.get("off_target_score", ""),
                "mfe": grna.get("mfe", ""),
                "accessibility": grna.get("accessibility", ""),
                "compatibility_score": compat_score,
            })

    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
