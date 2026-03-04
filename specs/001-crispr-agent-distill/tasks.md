# Tasks: CRISPR-Agent-Distill

**Input**: Design documents from `/specs/001-crispr-agent-distill/`
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/

**Tests**: Not explicitly requested. Test tasks omitted.

**Organization**: Tasks grouped by user story for independent implementation and testing.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization, packaging, and basic structure

- [X] T001 Create project directory structure per plan.md: `src/distilcas9/` with subdirectories `cli/`, `models/`, `distillation/`, `rl/`, `oracles/`, `grna/`, `data/`, `utils/` and `tests/unit/`, `tests/integration/`
- [X] T002 Create `pyproject.toml` with project metadata, dependencies (torch>=2.0.0, transformers>=4.30.0, fair-esm>=2.0.0, peft>=0.4.0, biopython>=1.81, viennarna>=2.5.0, numpy, pandas, scikit-learn), and CLI entry point `distilcas9` in `src/distilcas9/cli/main.py`
- [X] T003 [P] Create `__init__.py` files for all packages under `src/distilcas9/`
- [X] T004 [P] Create `.gitignore` entries for `models/`, `output/`, `data/`, `*.pt`, `*.ckpt`, `__pycache__/`
- [X] T005 [P] Set up symlinks to existing gencas9 data assets: `ln -s /extdata1/TJ/workspace/gencas9/models ./models_teacher` and `ln -s /extdata1/TJ/workspace/gencas9/data ./data`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that MUST be complete before ANY user story can be implemented

**This phase builds**: config management, logging, data I/O, oracle base classes, reference database, CLI scaffold, and core utility functions.

- [X] T006 Implement global configuration dataclass with all hyperparameters (RL, distillation, generation) in `src/distilcas9/utils/config.py`
- [X] T007 [P] Implement structured logging for reproducibility (FR-015): run logs, oracle evaluations, RL iterations — write to JSON in `src/distilcas9/utils/logging.py`
- [X] T008 [P] Implement core metrics utilities: Hamming distance computation, TM-score wrapper, batch diversity (pairwise Hamming), sequence validity checker in `src/distilcas9/utils/metrics.py`
- [X] T009 [P] Implement data format I/O: PDB reader/writer, FASTA reader/writer, JSON metadata I/O in `src/distilcas9/data/formats.py`
- [X] T010 [P] Implement reference Cas9 database loader with Hamming distance lookup (for novelty scoring, FR-007) in `src/distilcas9/data/reference_db.py`
- [X] T011 [P] Implement data loaders for CRISPR-Cas Atlas and OpenCRISPR-1 benchmark datasets in `src/distilcas9/data/loaders.py`
- [X] T012 Implement Oracle base class with `score()` and `score_batch()` interface per `contracts/oracle-interface.md` in `src/distilcas9/oracles/base.py`
- [X] T013 [P] Implement ESMFold oracle wrapper: load ESMFold model, predict structure from sequence, return pLDDT score in `src/distilcas9/oracles/esmfold.py`
- [X] T014 [P] Implement ProteinMPNN scoring oracle wrapper: load ProteinMPNN, score backbone designability in `src/distilcas9/oracles/proteinmpnn.py`
- [X] T015 [P] Implement PAM-activity predictor oracle by extending gencas9 `PAMPredictor` (add quantitative k_obs regression head, PAM sequence input embedding, uncertainty estimation) in `src/distilcas9/oracles/pam_activity.py`
- [X] T016 Implement composite scorer combining oracle results with 50% functional / 30% structural / 20% novelty weighting per FR-013 in `src/distilcas9/oracles/composite.py`
- [X] T017 Create CLI scaffold with Click/argparse: `main.py` entry point with subcommands `generate`, `optimize`, `evaluate`, `distill`, `grna` in `src/distilcas9/cli/main.py`
- [X] T017a [P] Configure type annotation enforcement: add mypy or pyright to `pyproject.toml` dev dependencies and create config section with strict mode for `src/distilcas9/`
- [X] T017b [P] Configure linting and formatting gate: add ruff check + black format verification as pre-commit hooks or Makefile targets, ensure `pyproject.toml` ruff/black settings are enforced

**Checkpoint**: Foundation ready — oracle pipeline, data I/O, config, logging, CLI scaffold, and code quality gates operational. User story implementation can begin.

---

## Phase 3: User Story 1 — Generate Novel Cas9 Backbone Structures (Priority: P1) — MVP

**Goal**: Generate structurally valid, novel Cas9 backbone structures from design constraints. Validate with ESMFold (pLDDT > 80) and novelty check (Hamming > 200).

**Independent Test**: Submit a design request with length ~1,300 residues. System returns backbone structures with pLDDT > 80 and Hamming distance > 200 from known Cas9s.

### Implementation for User Story 1

- [X] T018 [US1] Implement the shared geometric transformer trunk (12 IPA layers, 256 dim, pair representation, frame updates) in `src/distilcas9/models/student_agent.py`
- [X] T019 [P] [US1] Implement the structure head: SE(3)-equivariant frame prediction output for backbone generation in `src/distilcas9/models/structure_head.py`
- [X] T020 [P] [US1] Implement the fake score network (lightweight 4-layer version of trunk for SiD training) in `src/distilcas9/models/fake_score_net.py`
- [X] T021 [US1] Implement backbone generation pipeline: load student model, accept DesignRequest parameters (length, topology, PAM preferences), generate batch of 256 candidate backbones, save as PDB files in `src/distilcas9/models/student_agent.py` (extend with `generate_backbones()` method)
- [X] T022 [US1] Implement structural validation pipeline: run ESMFold oracle on generated backbones, filter by pLDDT > 80, compute Hamming distance from reference DB, flag valid/invalid candidates in `src/distilcas9/oracles/composite.py` (extend with `validate_backbones()`)
- [X] T023 [US1] Implement the `generate` CLI subcommand: parse design constraints, call generation pipeline, run validation, output PDB files + scores.csv + run_metadata.json in `src/distilcas9/cli/generate.py`
- [X] T024 [US1] Wire end-to-end: DesignRequest input → backbone generation → ESMFold validation → novelty check → ranked output with logging in `src/distilcas9/cli/generate.py`

**Checkpoint**: User Story 1 complete. `distilcas9 generate --length 1300 --batch-size 256` produces validated backbone structures.

---

## Phase 4: User Story 2 — Design Functional Sequences for Generated Backbones (Priority: P1)

**Goal**: Generate amino acid sequences for Cas9 backbones that fold correctly (TM-score > 0.8) and align with the OpenCRISPR-1 functional profile. Apply DPO alignment.

**Independent Test**: Provide a known-good backbone and verify generated sequences have predicted cleavage activity above baseline and self-consistency TM-score > 0.8.

### Implementation for User Story 2

- [X] T025 [P] [US2] Implement the sequence head: causal transformer (2 layers) + linear classifier for autoregressive amino acid generation in `src/distilcas9/models/sequence_head.py`
- [X] T026 [P] [US2] Implement the inverse folding head: GVP feature extractor + cross-attention + linear classifier for structure-conditioned sequence design in `src/distilcas9/models/inverse_folding_head.py`
- [X] T027 [US2] Integrate sequence and inverse folding heads into the student agent: add `generate_sequences()` method that takes backbone coords and outputs candidate amino acid sequences in `src/distilcas9/models/student_agent.py`
- [X] T028 [US2] Implement DPO trainer: preference pair construction from oracle scores (top 10% vs bottom 10%), DPO loss with beta=0.1, length normalization, reference model management, replay buffer in `src/distilcas9/rl/dpo.py`
- [X] T029 [US2] Implement DPO alignment pipeline: generate batch → score with composite oracle → construct preference pairs → run DPO gradient steps → iterate in `src/distilcas9/rl/dpo.py` (extend with `align()` method)
- [X] T030 [US2] Implement sequence validation: self-consistency check (fold sequence with ESMFold, compute TM-score against input backbone), functional alignment scoring against OpenCRISPR-1 profile in `src/distilcas9/oracles/composite.py` (extend)
- [X] T031 [US2] Extend `generate` CLI subcommand: after backbone generation, run sequence design, apply DPO alignment, output FASTA files + extended scores.csv in `src/distilcas9/cli/generate.py`

**Checkpoint**: User Story 2 complete. Full backbone→sequence pipeline operational with DPO-aligned sequences.

---

## Phase 5: User Story 3 — Run Agentic RL Optimization Loop (Priority: P2)

**Goal**: Iteratively improve Cas9 designs via RL. Generator proposes designs, oracles score them, GRPO updates the policy. Agentic self-correction modifies prompts when candidates fail filters.

**Independent Test**: Run RL loop for N iterations. Verify average composite score improves and agentic prompting recovers >60% of failing candidates.

**Dependencies**: Requires US1 (backbone generation) and US2 (sequence design) to be functional.

### Implementation for User Story 3

- [X] T032 [P] [US3] Implement GRPO algorithm: within-batch advantage normalization (groups of 8-16), KL penalty against reference policy, gradient clipping, temperature annealing in `src/distilcas9/rl/grpo.py`
- [X] T033 [P] [US3] Implement composite reward function: 50% functional + 30% structural + 20% novelty with soft threshold shaping at pLDDT=80 and Hamming=200 boundaries in `src/distilcas9/rl/rewards.py`
- [X] T034 [P] [US3] Implement mode collapse detection: pairwise Hamming distance monitoring, single-linkage clustering (>30% in one cluster = trigger), effective sequence count via Shannon entropy in `src/distilcas9/rl/diversity.py`
- [X] T035 [P] [US3] Implement diversity recovery mechanisms: temperature increase, nucleus sampling adjustment, diversity bonus reward term, replay buffer injection in `src/distilcas9/rl/diversity.py` (extend)
- [X] T036 [US3] Implement agentic self-correction controller: rule-based state machine for failure classification (structural failure, undesignable, no functional candidates, novelty collapse) with prompt modification rules and configurable max retries in `src/distilcas9/rl/agentic_controller.py`
- [X] T037 [US3] Implement RL hyperparameter config dataclass: GRPO params, reward weights, curriculum schedule (structural-only first 20-30 iter, then add functional, then novelty), diversity thresholds in `src/distilcas9/rl/config.py`
- [X] T038 [US3] Implement the full RL episode loop: generate batch → oracle evaluation → compute rewards → GRPO update → diversity check → agentic correction if needed → log episode → checkpoint saving in `src/distilcas9/rl/grpo.py` (extend with `run_episode()` and `optimize()` methods)
- [X] T039 [US3] Implement the `optimize` CLI subcommand: load student checkpoint, run RL loop for N iterations, save per-episode logs + checkpoints + metrics.csv + best_candidates.fasta, support `--resume` in `src/distilcas9/cli/optimize.py`

**Checkpoint**: User Story 3 complete. `distilcas9 optimize --iterations 100` runs the full agentic RL loop with self-correction.

---

## Phase 6: User Story 4 — Distill Teacher Models into Student Agent (Priority: P2)

**Goal**: Create the lightweight student agent by distilling RFdiffusion (SiD), ProGen2 (KL logit matching), and ESM-IF1 (KL logit matching) into the unified architecture.

**Independent Test**: Compare student output quality and inference speed against teacher models on a held-out benchmark. Student should be within 10% quality and 4x faster.

**Dependencies**: Requires US1 (student architecture exists). Can run in parallel with US2/US3 on separate GPU.

### Implementation for User Story 4

- [X] T040 [P] [US4] Implement progressive distillation for warm-start: halve RFdiffusion steps iteratively (50→25→12→4) with score matching loss in `src/distilcas9/distillation/progressive.py`
- [X] T041 [P] [US4] Implement Score Identity Distillation (SiD): fake score network training inner loop, SE(3) translation + rotation score losses (R^3 MSE + SO(3) geodesic MSE), structural regularization in `src/distilcas9/distillation/sid.py`
- [X] T042 [P] [US4] Implement KL logit distillation for sequence head: temperature-scaled KL divergence from ProGen2 teacher logits, length normalization in `src/distilcas9/distillation/logit_kl.py`
- [X] T043 [P] [US4] Implement KL logit distillation for inverse folding head: structure-conditioned KL from ESM-IF1 teacher logits, GVP geometric feature augmentation in `src/distilcas9/distillation/logit_kl.py` (extend with `distill_inverse_folding()`)
- [X] T044 [US4] Implement multi-task distillation trainer: joint training with GradNorm dynamic loss weighting, staged training (structure first → add IF → add sequence → joint), PCGrad for gradient interference mitigation in `src/distilcas9/distillation/trainer.py`
- [X] T045 [US4] Implement distillation benchmarking: compare student vs teacher on held-out set (pLDDT, designability, sequence recovery), measure inference speedup, log quality tradeoffs in `src/distilcas9/distillation/trainer.py` (extend with `benchmark()`)
- [X] T046 [US4] Implement the `distill` CLI subcommand: accept teacher checkpoint paths, run staged distillation, save student checkpoint, output benchmark report in `src/distilcas9/cli/distill.py`

**Checkpoint**: User Story 4 complete. `distilcas9 distill` produces a student model 4x faster than the teacher ensemble.

---

## Phase 7: User Story 5 — Evaluate and Rank Cas9 Candidates (Priority: P3)

**Goal**: Score and rank a batch of Cas9 candidates across structural integrity, sequence novelty, and functional alignment. Output a ranked report.

**Independent Test**: Submit known Cas9 sequences (natural + synthetic). System correctly ranks them with composite scores.

**Dependencies**: Requires oracle infrastructure from Phase 2.

### Implementation for User Story 5

- [X] T047 [US5] Implement batch evaluation pipeline: take FASTA input, run all candidates through ESMFold + ProteinMPNN + PAM-activity oracles in parallel, compute composite scores in `src/distilcas9/oracles/composite.py` (extend with `evaluate_batch()`)
- [X] T048 [US5] Implement candidate ranking: sort by composite score (50/30/20 weighting), filter candidates meeting all thresholds (pLDDT>80, Hamming>200, cleavage>baseline), output ranked FASTA + scores CSV + summary JSON in `src/distilcas9/oracles/composite.py` (extend with `rank_candidates()`)
- [X] T049 [US5] Implement the `evaluate` CLI subcommand: accept FASTA input + reference DB path, run evaluation pipeline, output ranked results in `src/distilcas9/cli/evaluate.py`

**Checkpoint**: User Story 5 complete. `distilcas9 evaluate --sequences candidates.fasta` outputs ranked candidates with full scoring breakdown.

---

## Phase 8: Guide RNA Co-Design (FR-016, extends US2)

**Goal**: Co-design guide RNA sequences compatible with each generated Cas9 variant, optimizing for on-target activity and minimizing off-target effects.

**Dependencies**: Requires US2 (candidate sequences exist). Reuses gencas9 sgRNA infrastructure.

- [ ] T050 [P] [US2] Migrate and adapt gRNA designer from gencas9 `sgrna/sgrna_designer.py` into `src/distilcas9/grna/designer.py` — protein-conditioned scoring using ESM-2 PI domain embeddings
- [ ] T051 [P] [US2] Migrate and adapt gRNA scorer from gencas9 `sgrna/` (on-target, off-target, compatibility) into `src/distilcas9/grna/scorer.py`
- [ ] T052 [P] [US2] Migrate Cas9-gRNA compatibility checker from gencas9 `sgrna/compatibility.py` into `src/distilcas9/grna/compatibility.py`
- [ ] T053 [US2] Implement the `grna` CLI subcommand: accept Cas9 FASTA + target genome + region, run co-design pipeline, output gRNA designs CSV + full gRNA FASTA in `src/distilcas9/cli/grna.py`

**Checkpoint**: Guide RNA co-design functional. `distilcas9 grna` produces scored gRNA designs for any Cas9 candidate.

---

## Phase 9: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect multiple user stories

- [ ] T054 [P] Add `--config` JSON file support to all CLI subcommands for batch configuration in `src/distilcas9/cli/main.py`
- [ ] T055 [P] Add checkpoint resume support across all pipelines: `--resume` flag for distillation and RL loop in `src/distilcas9/utils/config.py`
- [ ] T056 Validate end-to-end pipeline per `quickstart.md`: setup → distill → generate → evaluate → optimize → grna
- [ ] T057 [P] Add GPU memory optimization: mixed precision (bf16), gradient checkpointing for H200 in `src/distilcas9/utils/config.py`
- [ ] T058 Performance validation: verify SC-004 (4x speedup), SC-001 (80% pLDDT>80), SC-005 (30% improvement after 100 RL iterations) against success criteria

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories
- **US1 Backbone Gen (Phase 3)**: Depends on Phase 2
- **US2 Sequence Design (Phase 4)**: Depends on Phase 2 + US1 (student architecture from T018)
- **US3 RL Loop (Phase 5)**: Depends on US1 + US2 (full generation pipeline)
- **US4 Distillation (Phase 6)**: Depends on Phase 2 + US1 (student architecture from T018). Can run in parallel with US2/US3 on separate GPU.
- **US5 Evaluation (Phase 7)**: Depends on Phase 2 (oracle infrastructure). Can start after Phase 2.
- **gRNA Co-Design (Phase 8)**: Depends on US2 (candidate sequences)
- **Polish (Phase 9)**: Depends on all desired user stories

### User Story Dependencies

- **US1 (P1)**: After Phase 2 — no dependencies on other stories
- **US2 (P1)**: After Phase 2 + needs student architecture from US1 (T018)
- **US3 (P2)**: After US1 + US2 — needs full generation pipeline
- **US4 (P2)**: After Phase 2 + US1 architecture — can parallel with US2/US3
- **US5 (P3)**: After Phase 2 — only needs oracle infrastructure

### Within Each User Story

- Models before services
- Services before CLI integration
- Core implementation before validation/logging

### Parallel Opportunities

- **Phase 2**: T007, T008, T009, T010, T011 all parallel; T013, T014, T015 all parallel
- **Phase 3**: T019, T020 parallel (different files)
- **Phase 4**: T025, T026 parallel (different heads)
- **Phase 5**: T032, T033, T034, T035 all parallel (different files)
- **Phase 6**: T040, T041, T042, T043 all parallel (different distillation methods)
- **Phase 8**: T050, T051, T052 all parallel (different gRNA components)
- **US4 and US5 can run in parallel** after Phase 2 + US1 architecture

---

## Parallel Example: Phase 2 (Foundational)

```
# Launch all parallel foundational tasks:
T007: Structured logging in src/distilcas9/utils/logging.py
T008: Metrics utilities in src/distilcas9/utils/metrics.py
T009: Data format I/O in src/distilcas9/data/formats.py
T010: Reference Cas9 DB in src/distilcas9/data/reference_db.py
T011: Data loaders in src/distilcas9/data/loaders.py

# Then after T012 (oracle base):
T013: ESMFold oracle in src/distilcas9/oracles/esmfold.py
T014: ProteinMPNN oracle in src/distilcas9/oracles/proteinmpnn.py
T015: PAM-activity oracle in src/distilcas9/oracles/pam_activity.py
```

## Parallel Example: Phase 6 (Distillation)

```
# All distillation methods can be developed in parallel:
T040: Progressive distillation in src/distilcas9/distillation/progressive.py
T041: SiD distillation in src/distilcas9/distillation/sid.py
T042: KL logit (sequence) in src/distilcas9/distillation/logit_kl.py
T043: KL logit (inverse folding) in src/distilcas9/distillation/logit_kl.py
```

---

## Implementation Strategy

### MVP First (US1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL — blocks all stories)
3. Complete Phase 3: US1 — Backbone Generation
4. **STOP and VALIDATE**: Generate backbones, check pLDDT > 80, verify novelty
5. Demo: `distilcas9 generate --length 1300`

### Incremental Delivery

1. Setup + Foundational → Foundation ready
2. Add US1 → Backbone generation working (MVP!)
3. Add US2 → Full backbone→sequence pipeline with DPO
4. Add US4 → Fast student model (4x speedup)
5. Add US3 → Agentic RL optimization loop
6. Add US5 → Evaluation and ranking pipeline
7. Add gRNA → Guide RNA co-design
8. Polish → End-to-end validation against success criteria

### Recommended Priority

US4 (distillation) is listed as P2 but is an **enabling prerequisite** for practical US3 (RL loop) performance. Recommended order: US1 → US2 → US4 → US3 → US5 → gRNA.

---

## Notes

- [P] tasks = different files, no dependencies
- [Story] label maps task to specific user story for traceability
- Heavy reuse from gencas9 codebase — migrate components, don't rewrite
- Existing ProGen2 checkpoints at `models_teacher/progen2_xlarge_cas9_stage80/` are the sequence teacher
- All oracle wrappers should conform to `contracts/oracle-interface.md`
- All CLI commands should conform to `contracts/cli-interface.md`
- File-based storage throughout (PDB, FASTA, JSON, CSV) — no database
