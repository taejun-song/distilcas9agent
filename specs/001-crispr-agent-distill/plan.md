# Implementation Plan: CRISPR-Agent-Distill

**Branch**: `001-crispr-agent-distill` | **Date**: 2026-03-04 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/001-crispr-agent-distill/spec.md`
**Existing Codebase**: `/extdata1/TJ/workspace/gencas9` — mature Python project with ProGen2 fine-tuning, PAM predictor, sgRNA designer, RL infrastructure, and parallel execution.

## Summary

Build an autonomous agent framework for de novo CRISPR-Cas9 variant design by distilling three teacher models (RFdiffusion, ProGen2, ESM-IF1) into a unified student agent optimized via RL. The student uses SiD for fast backbone generation, DPO for sequence alignment to the OpenCRISPR-1 functional profile, and GRPO for iterative design optimization through computational oracles. Leverages extensive existing infrastructure from the gencas9 codebase.

## Technical Context

**Language/Version**: Python 3.10+ (matches existing gencas9 codebase)
**Primary Dependencies**: PyTorch >=2.0.0, transformers >=4.30.0, fair-esm >=2.0.0, peft >=0.4.0, BioPython >=1.81, ViennaRNA >=2.5.0
**Storage**: File-based (PDB, FASTA, JSON, CSV) — consistent with existing gencas9 patterns
**Testing**: pytest (existing gencas9 test setup)
**Target Platform**: Linux server with H200 GPUs (141 GB HBM3e)
**Project Type**: CLI tool + Python library
**Performance Goals**: 4x end-to-end speedup over teacher ensemble (SC-004); 256 candidates per batch; 100 RL iterations per optimization run
**Constraints**: H200 GPU memory (141 GB); ~1,300-residue Cas9 sequences; batch size 256
**Scale/Scope**: Research pipeline, single-user batch mode

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

**Evaluated against**: Constitution v1.0.0 (ratified 2026-03-04)

| Principle | Status | Notes |
|-----------|--------|-------|
| I. First-Principles Thinking | PASS | Architecture derived from decomposition of teacher capabilities into trunk + heads. SiD chosen via first-principles analysis of diffusion step reduction. |
| II. Scientific Rigor | PASS | Evaluation metrics defined before experiments (pLDDT > 80, Hamming > 200, composite scoring). Reproducibility via seed + logging (FR-015). |
| III. Algorithmic Elegance | PASS | Shared trunk with task-specific heads minimizes redundancy. GRPO chosen over PPO to eliminate value network overhead. |
| Engineering Standards — Design Principles | PASS | Clear oracle interface contracts, separation of concerns across modules, pure scoring functions. |
| Engineering Standards — Performance | PASS | GPU/CPU tradeoffs explicit (H200 targeting), parallelism identified per phase, mixed precision planned (T057). |
| Engineering Standards — Code Quality Gates | REQUIRES TASK | Type annotations (MUST) and linting/formatting enforcement (MUST) need explicit setup tasks. See tasks.md remediation. |
| Research Engineering — Experiment Practice | PASS | Experiment tracking via structured logging (FR-015). Code version via git hash. |
| Research Engineering — Problem Solving Protocol | PASS | research.md documents candidate approaches and tradeoff evaluation for all 6 research topics. |

**Post-Phase 1 re-check**: One gap identified — Code Quality Gates require type annotation enforcement and linting setup tasks (added to tasks.md Phase 2). All other principles satisfied.

## Project Structure

### Documentation (this feature)

```text
specs/001-crispr-agent-distill/
├── plan.md              # This file
├── research.md          # Phase 0 output (6 research topics resolved)
├── data-model.md        # Phase 1 output (7 entities)
├── quickstart.md        # Phase 1 output
├── contracts/
│   ├── cli-interface.md # CLI command contracts
│   └── oracle-interface.md # Oracle API contracts
├── checklists/
│   └── requirements.md  # Spec quality checklist
└── tasks.md             # Phase 2 output (/speckit.tasks)
```

### Source Code (repository root)

```text
src/
├── distilcas9/
│   ├── __init__.py
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── main.py              # CLI entry point (distilcas9 command)
│   │   ├── generate.py          # generate subcommand
│   │   ├── optimize.py          # optimize subcommand (RL loop)
│   │   ├── evaluate.py          # evaluate subcommand
│   │   ├── distill.py           # distill subcommand
│   │   └── grna.py              # grna subcommand
│   ├── models/
│   │   ├── __init__.py
│   │   ├── student_agent.py     # Unified student model (shared trunk + 3 heads)
│   │   ├── structure_head.py    # SiD-distilled backbone generator
│   │   ├── sequence_head.py     # ProGen2-distilled sequence generator
│   │   ├── inverse_folding_head.py  # ESM-IF1-distilled inverse folder
│   │   └── fake_score_net.py    # SiD fake score network
│   ├── distillation/
│   │   ├── __init__.py
│   │   ├── sid.py               # Score Identity Distillation
│   │   ├── progressive.py       # Progressive distillation (warm-start)
│   │   ├── logit_kl.py          # KL logit distillation (seq + IF heads)
│   │   └── trainer.py           # Multi-task distillation trainer
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── grpo.py              # GRPO algorithm
│   │   ├── dpo.py               # DPO alignment
│   │   ├── rewards.py           # Composite reward function
│   │   ├── agentic_controller.py  # Rule-based self-correction state machine
│   │   ├── diversity.py         # Mode collapse detection + recovery
│   │   └── config.py            # RL hyperparameter config
│   ├── oracles/
│   │   ├── __init__.py
│   │   ├── base.py              # Oracle base class
│   │   ├── esmfold.py           # ESMFold structural oracle
│   │   ├── proteinmpnn.py       # ProteinMPNN designability oracle
│   │   ├── pam_activity.py      # PAM-activity predictor (extend from gencas9)
│   │   └── composite.py         # Composite scorer (50/30/20 weighting)
│   ├── grna/                    # Reuse/extend from gencas9/sgrna/
│   │   ├── __init__.py
│   │   ├── designer.py          # gRNA co-design logic
│   │   ├── scorer.py            # On/off-target scoring
│   │   └── compatibility.py     # Cas9-gRNA compatibility
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loaders.py           # Data loading utilities
│   │   ├── reference_db.py      # Known Cas9 reference database
│   │   └── formats.py           # PDB/FASTA/JSON I/O
│   └── utils/
│       ├── __init__.py
│       ├── logging.py           # Structured logging (FR-015)
│       ├── metrics.py           # Hamming distance, TM-score, diversity
│       └── config.py            # Global config

tests/
├── unit/
│   ├── test_rewards.py
│   ├── test_diversity.py
│   ├── test_agentic_controller.py
│   ├── test_composite_scorer.py
│   └── test_metrics.py
├── integration/
│   ├── test_oracle_pipeline.py
│   ├── test_generation_pipeline.py
│   └── test_rl_loop.py
└── conftest.py

models/                          # Model checkpoints (gitignored)
data/                            # Data assets (symlinked from gencas9)
output/                          # Generation/evaluation outputs (gitignored)
```

**Structure Decision**: Single-project CLI tool + library. Mirrors the existing gencas9 `src/gencas9/` layout. Heavy reuse of gencas9 components (PAM predictor, sgRNA designer, parallel execution, data loaders, structure utilities) via direct import or code migration.

## Complexity Tracking

No constitution violations to justify.
