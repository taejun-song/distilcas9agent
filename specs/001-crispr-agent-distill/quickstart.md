# Quickstart: CRISPR-Agent-Distill

## Prerequisites

- Python 3.10+
- CUDA-capable GPU (H200 recommended, 141 GB HBM3e)
- Teacher model weights: RFdiffusion, ProGen2 (available at `gencas9/models/progen2_xlarge_cas9_stage80/`), ESM-IF1
- Reference Cas9 database (available at `gencas9/data/reference/`)
- CRISPR-Cas Atlas data (available at `gencas9/data/crispr_atlas/`)

## Setup

```bash
git clone <repo> && cd distilcas9agent
pip install -e ".[all]"

# Link existing gencas9 data assets
ln -s /extdata1/TJ/workspace/gencas9/models ./models_teacher
ln -s /extdata1/TJ/workspace/gencas9/data ./data
```

## Step 1: Distill Teacher Models

```bash
distilcas9 distill \
  --teacher-struct ./models_teacher/rfdiffusion/ \
  --teacher-seq ./models_teacher/progen2_xlarge_cas9_stage80/ \
  --teacher-if ./models_teacher/esm_if1/ \
  --output-dir ./models/student_v1/ \
  --strategy sid \
  --steps 50000
```

## Step 2: Generate Candidates

```bash
distilcas9 generate \
  --length 1300 \
  --batch-size 256 \
  --pam NGG \
  --checkpoint ./models/student_v1/ \
  --output-dir ./output/gen_001/
```

## Step 3: Evaluate

```bash
distilcas9 evaluate \
  --sequences ./output/gen_001/sequences/candidates.fasta \
  --reference-db ./data/reference/known_cas9.fasta \
  --output-dir ./output/eval_001/
```

## Step 4: RL Optimization

```bash
distilcas9 optimize \
  --checkpoint ./models/student_v1/ \
  --iterations 100 \
  --batch-size 256 \
  --output-dir ./output/rl_001/
```

## Step 5: Guide RNA Co-Design

```bash
distilcas9 grna \
  --cas9-sequences ./output/rl_001/best_candidates.fasta \
  --target-genome hg38 \
  --top-k 5 \
  --output-dir ./output/grna_001/
```

## Key Dependencies (from existing gencas9)

| Dependency | Version | Purpose |
|------------|---------|---------|
| torch | >=2.0.0 | Model training/inference |
| transformers | >=4.30.0 | ProGen2, ESM-2 |
| fair-esm | >=2.0.0 | ESMFold, ESM-IF1 |
| biopython | >=1.81 | Sequence/structure I/O |
| peft | >=0.4.0 | Parameter-efficient fine-tuning |
| viennarna | >=2.5.0 | gRNA structure prediction |
| numpy, pandas, scikit-learn | latest | Data processing |
