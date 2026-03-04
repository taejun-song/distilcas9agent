# CLI Interface Contract: CRISPR-Agent-Distill

## Commands

### `distilcas9 generate`

Generate novel Cas9 candidates (backbone + sequence).

```
distilcas9 generate \
  --length 1300 \
  --batch-size 256 \
  --pam NGG \
  --topology "helix-loop-helix" \
  --temperature 0.8 \
  --output-dir ./output/run_001 \
  --checkpoint ./models/student_v1/
```

**Input**: Design constraints via CLI args or JSON config file (`--config design.json`)
**Output**: Directory containing:
- `backbones/` — PDB files for generated structures
- `sequences/` — FASTA files for designed sequences
- `scores.csv` — Composite scores and per-oracle breakdowns
- `run_metadata.json` — Full run parameters and reproducibility info

**Exit codes**: 0 (success), 1 (generation error), 2 (invalid config)

### `distilcas9 optimize`

Run the agentic RL optimization loop on generated candidates.

```
distilcas9 optimize \
  --checkpoint ./models/student_v1/ \
  --iterations 100 \
  --batch-size 256 \
  --output-dir ./output/rl_run_001/ \
  --resume  # resume from last checkpoint if exists
```

**Input**: Student model checkpoint + RL config
**Output**: Directory containing:
- `episodes/` — Per-episode logs (candidates, scores, prompt modifications)
- `checkpoints/` — Model checkpoints saved every N iterations
- `metrics.csv` — Per-iteration aggregate metrics (mean score, diversity, KL)
- `best_candidates.fasta` — Top-ranked candidates across all iterations

### `distilcas9 evaluate`

Score and rank a batch of Cas9 candidates through the oracle pipeline.

```
distilcas9 evaluate \
  --sequences ./candidates.fasta \
  --output-dir ./output/eval_001/ \
  --oracles esmfold,proteinmpnn,pam_activity \
  --reference-db ./data/reference/known_cas9.fasta
```

**Input**: FASTA file of candidate sequences
**Output**:
- `scores.csv` — Per-candidate scores (pLDDT, designability, PAM activity, Hamming, composite)
- `ranked_candidates.fasta` — Sequences ordered by composite score
- `report.json` — Summary statistics

### `distilcas9 distill`

Run knowledge distillation from teacher models to student agent.

```
distilcas9 distill \
  --teacher-struct ./models/rfdiffusion/ \
  --teacher-seq ./models/progen2_xlarge_cas9_stage80/ \
  --teacher-if ./models/esm_if1/ \
  --output-dir ./models/student_v1/ \
  --strategy sid \
  --steps 50000
```

**Input**: Teacher model checkpoints
**Output**: Student model checkpoint directory

### `distilcas9 grna`

Co-design guide RNAs for Cas9 candidates.

```
distilcas9 grna \
  --cas9-sequences ./candidates.fasta \
  --target-genome hg38 \
  --target-region chr1:1000000-2000000 \
  --top-k 5 \
  --output-dir ./output/grna_001/
```

**Input**: Cas9 candidate sequences + target genome info
**Output**:
- `grna_designs.csv` — gRNA spacers with on/off-target scores per Cas9 candidate
- `grna_sequences.fasta` — Full gRNA sequences (spacer + scaffold)

## Common Options

All commands accept:
- `--device cuda:0` — GPU device
- `--seed 42` — Random seed for reproducibility
- `--log-level INFO` — Logging verbosity
- `--config <file.json>` — JSON config file (overrides CLI args)
- `--format json|csv|fasta` — Output format preference

## File Formats

| Format | Extension | Usage |
|--------|-----------|-------|
| PDB | `.pdb` | Backbone structures |
| FASTA | `.fasta` | Protein/gRNA sequences |
| CSV | `.csv` | Scores and metrics |
| JSON | `.json` | Metadata, configs, logs |
