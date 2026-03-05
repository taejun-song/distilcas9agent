# Feature Specification: CRISPR-Agent-Distill

**Feature Branch**: `001-crispr-agent-distill`
**Created**: 2026-03-04
**Status**: Draft
**Input**: User description: "Develop an autonomous agent framework for the de novo design of CRISPR-Cas9 variants by distilling general protein generative models and optimizing them via Reinforcement Learning (RL)."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Generate Novel Cas9 Backbone Structures (Priority: P1)

A protein engineer wants to generate structurally valid Cas9 backbone structures that are novel relative to known natural Cas9 proteins. The researcher provides design constraints (e.g., target protein length, domain topology), and the system produces candidate 3D backbone structures using its distilled structural generator. Each candidate is automatically validated for structural integrity before being presented to the user.

**Why this priority**: Backbone generation is the foundational capability. Without structurally valid scaffolds, no downstream sequence design or functional optimization is possible. This is the core MVP deliverable.

**Independent Test**: Can be fully tested by submitting a design request with specified length/topology constraints and verifying that the system returns backbone structures with pLDDT > 80 as assessed by the built-in structural validation oracle.

**Acceptance Scenarios**:

1. **Given** the system is initialized with a distilled structural generator, **When** a researcher submits a design request specifying a target Cas9 length of ~1,300 residues, **Then** the system produces at least 5 candidate backbone structures, each scoring pLDDT > 80 on structural validation.
2. **Given** a design request is submitted, **When** generated backbones are evaluated, **Then** each backbone has a Hamming distance > 200 from any known natural Cas9 in the reference database.
3. **Given** the distilled model is used instead of the full teacher model, **When** backbone generation is triggered, **Then** the generation completes in fewer sampling steps than the undistilled baseline while maintaining equivalent structural quality.

---

### User Story 2 - Design Functional Sequences for Generated Backbones (Priority: P1)

A researcher has a set of candidate Cas9 backbone structures (from User Story 1 or externally provided) and needs amino acid sequences that fold into those structures while exhibiting functional properties aligned with high-performing CRISPR-Cas9 systems. The system uses its distilled sequence generator and applies DPO-based alignment to produce sequences that match the OpenCRISPR-1 functional profile.

**Why this priority**: Sequence design is inseparable from backbone generation for producing usable Cas9 candidates. Together with Story 1, this completes the core generative pipeline.

**Independent Test**: Can be tested by providing a known-good backbone structure and verifying that the system generates sequences with predicted cleavage activity and PAM-site compatibility above defined thresholds.

**Acceptance Scenarios**:

1. **Given** a valid Cas9 backbone structure, **When** the sequence generator produces candidate sequences, **Then** each sequence is predicted to fold back into the target backbone with high confidence (self-consistency TM-score > 0.8).
2. **Given** candidate sequences are generated, **When** evaluated against the OpenCRISPR-1 functional profile, **Then** at least 50% of candidates show predicted cleavage activity above the baseline threshold.
3. **Given** DPO alignment is applied, **When** comparing aligned vs. unaligned sequences, **Then** aligned sequences show measurably higher functional alignment scores.

---

### User Story 3 - Run Agentic RL Optimization Loop (Priority: P2)

A researcher wants to iteratively improve generated Cas9 designs beyond what single-shot generation produces. The system runs an agentic RL loop where the generator proposes designs, computational oracles score them, and the policy is updated to maximize designability and edit efficiency. If a candidate fails stability filters, the agent automatically adjusts its generation prompt and retries.

**Why this priority**: The RL loop is the differentiating "agentic" capability that moves the system beyond static generation into iterative self-improving design. It requires Stories 1 and 2 to be functional first.

**Independent Test**: Can be tested by running the RL loop for a fixed number of iterations and verifying that average design quality metrics improve monotonically across iterations.

**Acceptance Scenarios**:

1. **Given** the RL loop is initialized with the distilled generator and computational oracles, **When** the loop runs for N iterations, **Then** the average designability score of generated candidates improves over successive iterations.
2. **Given** a generated candidate fails a stability filter (pLDDT < 80), **When** the agentic prompting mechanism is triggered, **Then** the system automatically modifies the generation prompt and produces an improved candidate that passes the filter.
3. **Given** the RL loop completes, **When** the final batch of candidates is compared to the initial batch, **Then** the final batch shows higher composite design scores (50% functional + 30% structural + 20% novelty) and PAM-site compatibility.

---

### User Story 4 - Distill Teacher Models into Student Agent (Priority: P2)

A machine learning engineer wants to create a lightweight, fast student model by distilling knowledge from the three teacher models (structural, sequence, and inverse folding). The system supports Score Identity Distillation (SiD) for the structural diffusion model to reduce sampling steps, and standard distillation for the sequence and inverse folding components.

**Why this priority**: Distillation is an enabling capability that makes the system practical for iterative RL optimization. Without it, generation is too slow for the agentic loop.

**Independent Test**: Can be tested by comparing the student model's output quality and inference speed against the teacher models on a held-out benchmark set.

**Acceptance Scenarios**:

1. **Given** teacher models are available, **When** SiD distillation is run on the structural diffusion model, **Then** the student model generates backbones in at most 25% of the teacher's sampling steps while achieving at least 90% of the teacher's pLDDT scores.
2. **Given** all three teacher models are distilled, **When** the unified student agent is benchmarked, **Then** end-to-end inference time is at least 4x faster than running the three teachers sequentially.
3. **Given** a distilled student model, **When** evaluated on the CRISPR-Cas Atlas benchmark, **Then** the student's output quality falls within 10% of the teacher ensemble across all evaluation metrics.

---

### User Story 5 - Evaluate and Rank Cas9 Candidates (Priority: P3)

A researcher has a collection of generated Cas9 candidates and wants to evaluate and rank them according to structural integrity, sequence novelty, and functional alignment. The system runs all candidates through the computational oracle pipeline and returns a ranked report.

**Why this priority**: Evaluation is the final gate before experimental validation. It is important but depends on generation and optimization being functional first.

**Independent Test**: Can be tested by submitting a set of known Cas9 sequences (both natural and synthetic) and verifying that the system correctly ranks them by the defined metrics.

**Acceptance Scenarios**:

1. **Given** a batch of candidate Cas9 designs, **When** evaluation is triggered, **Then** each candidate receives scores for structural integrity (pLDDT), sequence novelty (Hamming distance), and functional alignment (cleavage activity + PAM compatibility).
2. **Given** candidates are scored, **When** ranking is computed, **Then** candidates are ordered by a composite score that weighs all three evaluation axes, and the top candidates satisfy all threshold criteria simultaneously.

---

### Edge Cases

- What happens when the structural generator produces a backbone that cannot be threaded with any viable amino acid sequence? The system flags the backbone as "undesignable" and excludes it from downstream processing.
- How does the system handle cases where SiD distillation degrades quality below acceptable thresholds? The system falls back to using additional sampling steps (up to the teacher's full step count) and logs a distillation quality warning.
- What happens when the RL loop converges to a narrow set of nearly identical designs (mode collapse)? The system detects low diversity in the candidate pool and injects exploration noise into the generation prompt.
- How does the system handle unavailable or failing computational oracles (e.g., ESMFold timeout)? The system retries with exponential backoff, and if the oracle remains unavailable, queues the candidate for later evaluation and proceeds with remaining oracles.
- What happens when no candidate in a generation batch meets the minimum pLDDT threshold of 80? The agentic prompting mechanism adjusts constraints (e.g., reduces target length, relaxes domain topology) and regenerates the batch, up to a configurable maximum retry count.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST accept design constraints (target protein length, domain topology, PAM-site preferences) as input to the generation pipeline. Default generation batch size is 256 candidates per run.
- **FR-002**: System MUST generate 3D Cas9 backbone structures using a distilled structural generator derived from the RFdiffusion teacher model.
- **FR-003**: System MUST apply Score Identity Distillation (SiD) to the structural diffusion model to reduce the number of sampling steps required for backbone generation.
- **FR-004**: System MUST generate amino acid sequences for given backbone structures using a distilled sequence generator derived from ProGen2 and ESM-IF1 teacher models.
- **FR-005**: System MUST apply Direct Preference Optimization (DPO) to align generated sequences with the OpenCRISPR-1 functional profile. Preference pairs are constructed automatically by using computational oracle scores to rank generated candidates into chosen (high-scoring) and rejected (low-scoring) pairs.
- **FR-006**: System MUST validate all generated structures for structural integrity using the ESMFold oracle, requiring pLDDT > 80.
- **FR-007**: System MUST validate sequence novelty by computing Hamming distance from known natural Cas9 proteins, requiring distance > 200.
- **FR-008**: System MUST predict cleavage activity and PAM-site compatibility for each generated candidate using the custom PAM-activity predictor oracle. The baseline cleavage activity threshold is defined as the median predicted k_obs of OpenCRISPR-1 on its validated target panel.
- **FR-009**: System MUST score sequence designability using the ProteinMPNN-scoring oracle.
- **FR-010**: System MUST support an agentic RL optimization loop where the generator policy is iteratively refined based on oracle feedback.
- **FR-011**: System MUST implement agentic prompting: when a generated candidate fails stability filters, the system automatically modifies the input prompt and regenerates.
- **FR-012**: System MUST produce a unified, lightweight student agent that consolidates structural, sequence, and inverse folding capabilities into a single model.
- **FR-013**: System MUST rank candidates by a composite score weighted as follows: 50% functional alignment, 30% structural integrity, 20% sequence novelty.
- **FR-014**: System MUST detect mode collapse in the RL loop (low diversity in candidate pool) and inject exploration noise to maintain diversity.
- **FR-015**: System MUST log all generation runs, oracle evaluations, and RL loop iterations for reproducibility and auditability.
- **FR-016**: System MUST co-design guide RNA sequences compatible with each generated Cas9 variant, optimizing for on-target activity and minimizing off-target effects.

### Key Entities

- **Design Request**: A user-submitted specification containing target protein length, domain topology constraints, PAM-site preferences, and generation parameters. Serves as the entry point to the pipeline.
- **Backbone Structure**: A 3D protein backbone (coordinates of N, CA, C, O atoms) generated by the structural generator. Associated with a pLDDT score, generation metadata, and zero or more candidate sequences.
- **Candidate Sequence**: An amino acid sequence designed for a specific backbone structure. Associated with designability score, functional alignment score, cleavage activity prediction, PAM compatibility, and Hamming distance from known Cas9s.
- **Teacher Model**: One of three pretrained protein generative models (RFdiffusion, ProGen2, ESM-IF1) used as knowledge sources for distillation. Not called directly during production inference after distillation.
- **Student Agent**: The unified distilled model that combines structural generation, sequence design, and inverse folding capabilities. Serves as the RL policy being optimized.
- **Computational Oracle**: An evaluation function (ESMFold, ProteinMPNN-scoring, or PAM-activity predictor) that scores candidate designs. Used as the reward signal in the RL loop.
- **RL Episode**: A single iteration of the agentic loop: prompt construction, candidate generation, oracle evaluation, and policy update. Contains generation parameters, candidates produced, scores received, and prompt modifications.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: The system generates novel Cas9 backbone structures where at least 80% of candidates achieve pLDDT > 80 on structural validation.
- **SC-002**: Generated Cas9 sequences have a Hamming distance > 200 from all known natural Cas9 proteins in the reference database.
- **SC-003**: At least 50% of generated candidates show predicted cleavage activity (k_obs) above the median predicted k_obs of OpenCRISPR-1 on its validated target panel.
- **SC-004**: The distilled student agent completes end-to-end design (backbone + sequence) at least 4x faster than the teacher model ensemble.
- **SC-005**: After 100 iterations of the RL optimization loop, the average composite design score of generated candidates improves by at least 30% relative to the average composite score of the iteration-0 (pre-RL) generation batch.
- **SC-006**: The agentic prompting mechanism successfully recovers at least 60% of candidates that initially fail stability filters (pLDDT < 80) through automatic prompt modification.
- **SC-007**: The system maintains candidate diversity throughout the RL loop, with no single sequence cluster comprising more than 30% of the total candidate pool.
- **SC-008**: All generation runs, evaluations, and RL iterations are fully logged and reproducible given the same random seed and input parameters.

## Clarifications

### Session 2026-03-04

- Q: How should the composite candidate ranking score be weighted across the three evaluation axes? → A: Function-dominant weighting: 50% functional alignment, 30% structural integrity, 20% sequence novelty.
- Q: What is explicitly out of scope for this system? → A: Guide RNA co-design is in scope. Wet-lab integration, experimental protocol generation, and other Cas families (Cas12, Cas13) are out of scope.
- Q: Where do DPO preference pairs come from for sequence alignment training? → A: Oracle-ranked pairs — automatically constructed by using computational oracle scores to rank generated candidates into chosen/rejected pairs.
- Q: What is the default generation batch size? → A: 256 candidates per generation run, targeting H200 GPUs.
- Q: Should the system include biosafety filtering for generated designs? → A: No filtering; biosafety review is the researcher's responsibility.

## Out of Scope

- Wet-lab integration or experimental protocol generation
- Support for non-Cas9 CRISPR families (Cas12, Cas13, etc.)
- Real-time interactive service (system operates as a batch pipeline)

## Assumptions

- The user has access to pretrained weights for RFdiffusion, ProGen2, and ESM-IF1 teacher models.
- A reference database of known natural Cas9 protein sequences is available for novelty computation.
- The CRISPR-Cas Atlas and OpenCRISPR-1 benchmark datasets are accessible for training and evaluation.
- Sufficient GPU compute is available for distillation, RL training, and oracle inference (target hardware: H200 GPUs with 141 GB HBM3e).
- The PAM-activity predictor oracle will be developed as a custom component of this project, trained on existing PAM-activity datasets.
- Standard file formats are used: PDB for structures, FASTA for sequences, JSON for metadata and logs.
- The system operates as a batch-mode computational pipeline (not a real-time interactive service).
- Biosafety review of generated Cas9 designs is the researcher's responsibility; the system does not include automated biosafety filtering.
