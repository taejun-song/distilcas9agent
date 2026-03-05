# Research: CRISPR-Agent-Distill

**Date**: 2026-03-04
**Feature**: 001-crispr-agent-distill
**Existing Codebase**: `/extdata1/TJ/workspace/gencas9` — mature Python codebase with ProGen2 fine-tuning (80+ stages), AF3 evaluation, PAM predictor, sgRNA designer, RL infrastructure, and parallel execution.

## R1: Score Identity Distillation (SiD) for Backbone Generation

**Decision**: Adopt SiD as the primary distillation strategy for the RFdiffusion-style SE(3) diffusion model, with progressive distillation as warm-start.

**Rationale**:
- SiD avoids backpropagating through the teacher ODE, making training 3-5x cheaper than consistency distillation
- The Tweedie/score identity holds on Riemannian manifolds (SE(3)) with appropriate modifications
- Achieves 40-50x sampling acceleration (50 steps → 1 step) at manageable quality cost
- Warm-start from pretrained teacher weights provides strong initialization

**Key Implementation Details**:
- SE(3) adaptation: separate translation (R^3 MSE) and rotation (SO(3) geodesic MSE) score losses
- Fake score network: lightweight 4-layer version of teacher architecture, trained in 5-10 step inner loop
- Student architecture: copy teacher weights, same backbone (IPA layers), fix t=T for one-step generation
- Staged training: progressive distillation warm-start (50→4 steps), then full SiD (4→1 steps), then structural refinement
- Expected quality: pLDDT within 2-5 points of teacher at 2 steps, 5-10 points at 1 step

**Alternatives Considered**:
- Consistency Models (CTM): more stable on curved manifolds but requires ODE unrolling during training (expensive)
- Progressive Distillation: simpler but multiplicative quality degradation across stages; used as warm-start only
- DDIM/DPM-Solver: free 3x speedup with no training, but cannot reach 1-step; adopt immediately as baseline

## R2: DPO for Sequence Alignment

**Decision**: Use offline DPO with oracle-ranked preference pairs applied to ProGen2 (already fine-tuned in gencas9 repo, 80+ stages on Cas9 data).

**Rationale**:
- DPO requires only 2x forward passes (policy + reference) vs PPO's 3-4x — critical at 1,368-residue Cas9 lengths
- Oracle evaluation (ESMFold + PAM predictor) is expensive; DPO decouples oracle from gradient computation
- Native for discrete autoregressive token sequences (ProGen2 architecture)
- The existing gencas9 codebase already has ProGen2 fine-tuned through 80+ stages — this becomes `pi_ref`

**Key Implementation Details**:
- Preference pair construction: top 10% vs bottom 10% of each 256-candidate batch by composite oracle score
- Score margin weighting: weight DPO loss by `oracle_score(chosen) - oracle_score(rejected)`
- beta = 0.1 (anneal from 0.2), LR = 2e-6, effective batch = 64 preference pairs, 4-8 gradient steps per episode
- Length normalization: divide log-probs by sequence length to prevent short-sequence bias
- Rolling replay buffer of high-margin historical pairs (30-50% historical, 50-70% fresh)

**Alternatives Considered**:
- PPO: requires critic network (doubles memory), continuous reward signal (expensive oracle per step)
- REINFORCE: gradient variance at 1,368 tokens is prohibitive
- GFlowNet: strong diversity but incompatible with ProGen2 pretrained weights

## R3: RL Algorithm for Agentic Loop

**Decision**: Use GRPO (Group Relative Policy Optimization) as primary algorithm — a variance-reduced REINFORCE variant that eliminates the need for a separate value network.

**Rationale**:
- No separate critic/value network needed (saves memory on H200 for 1,368-residue sequences)
- Within-batch normalization (groups of 8-16 candidates) provides stable advantage estimates
- KL penalty against frozen reference policy prevents distribution collapse
- Natively episodic — matches the terminal-reward structure (oracle scores after full generation)
- The existing gencas9 RL infrastructure already has PPO config — GRPO is a simplification

**Key Implementation Details**:
- Composite reward: 50% functional (PAM activity), 30% structural (pLDDT), 20% novelty (Hamming distance)
- Soft threshold shaping at filter boundaries (pLDDT=80, Hamming=200) — no hard binary gates in reward
- Curriculum reward: structural-only first 20-30 iterations, then add functional, then novelty
- Mode collapse detection: pairwise Hamming distance monitoring + clustering (>30% in single cluster = trigger)
- Recovery: temperature increase, nucleus sampling adjustment, diversity bonus in reward, replay buffer injection

**Agentic Self-Correction (FR-011)**:
- Rule-based state machine controller (not a learned meta-controller)
- Failure modes: structural failure → reduce length; undesignable → new noise seed; no functional candidates → increase PAM conditioning; novelty collapse → increase temperature
- Max retry depth: configurable (default 3)

**Alternatives Considered**:
- PPO: viable fallback with shared-backbone critic head, but value network adds memory overhead
- SAC: requires continuous action space, not suitable for discrete token generation
- DPO (offline): already used for alignment stage; online RL provides iterative refinement on top

## R4: Unified Student Architecture

**Decision**: Shared SE(3) geometric transformer trunk (IPA, 12 layers, 256 dim) with three task-specific heads, following ESM3 multi-track design at 150-250M parameters.

**Rationale**:
- IPA layers from AlphaFold2/RFdiffusion provide SE(3) equivariance needed for structural tasks
- Trunk amortizes computation: one forward pass → three heads (vs three separate teacher models)
- Task token routing (prepended embedding) avoids MoE complexity at zero parameter cost
- 150-250M params total vs ~343M teacher ensemble → 1.7x smaller + SiD step reduction → 4-8x speedup

**Architecture**:
```
Input: per-residue (sequence_embed + structure_embed + noise_level_embed) → h_i ∈ R^256
Pair: PairEmbed(distance, orientation, seqpos) → z_ij ∈ R^128
Trunk: 12× GeomTransformerBlock(IPA + FFN + PairUpdate + FrameUpdate) → ~120M params
Heads:
  - Structure (SiD): SE(3)-equivariant frame prediction → ~15M
  - Sequence (ProGen2): causal transformer (2 layers) + linear classifier → ~10M
  - Inverse Folding (ESM-IF1): GVP + cross-attention + classifier → ~15M
```

**Training Strategy**: Joint distillation with GradNorm dynamic loss weighting. If gradient cosine similarity between task pairs < -0.3, switch to PCGrad (projected gradient).

**Alternatives Considered**:
- Three separate distilled models: doesn't meet FR-012 (unified agent), misses trunk amortization
- ESM3-style discrete structure tokens (VQ-VAE): degrades coordinate precision at 1,300 residues
- MoE routing: training instability, unnecessary at 150-250M scale

## R5: Guide RNA Co-Design

**Decision**: Protein-conditioned transfer learning framework combining fine-tuned deep learning scorer + variant-aware off-target pipeline. Leverage existing gencas9 sgRNA designer (`src/gencas9/sgrna/`).

**Rationale**:
- Wild-type scoring models (Rule Set 2, DeepCRISPR) are calibrated for SpCas9 only
- ESM-2 embeddings of the PI domain capture PAM-recognition logic implicitly
- The existing gencas9 codebase already has sgRNA designer, scaffold predictor, compatibility checker, and structure analyzer — reuse these components

**Co-Design Pipeline**:
1. Determine PAM landscape from PI domain of novel Cas9 variant
2. Generate candidate gRNA spacers for accessible PAMs in target genome
3. Apply protein-conditioned scoring (ESM-2 PI domain embedding + spacer features)
4. Off-target prediction using variant-specific PAM (replace NGG with actual PAM in Cas-OFFinder)
5. Select top gRNAs balancing on-target, off-target, chromatin accessibility

**Existing Components to Reuse**:
- `sgrna/sgrna_designer.py`: core gRNA design logic
- `sgrna/scaffold_predictor.py`: scaffold prediction for novel Cas9 variants
- `sgrna/compatibility.py`: Cas9-gRNA compatibility checking
- `sgrna/structure_analyzer.py`: RNA structure analysis
- `sgrna/reference_scaffolds.py`: reference scaffold database

## R6: PAM-Activity Predictor Oracle

**Decision**: Dual-head ESM-2 fine-tuned regression model. The existing gencas9 `PAMPredictor` class already implements this exact architecture — reuse and extend it.

**Rationale**:
- ESM-2 (650M) pretrained on 250M proteins captures evolutionary PAM-recognition patterns
- HT-PAMDA dataset (~1.6M labeled variant-PAM pairs) is sufficient for fine-tuning regression heads
- Dual-head design (PAM compatibility + cleavage activity) matches the biology: PI domain → PAM, full sequence → cleavage
- The existing `PAMPredictor` in gencas9 already uses ESM2 with binary + multiclass heads — extend with quantitative regression head

**Existing Implementation** (`gencas9/models/pam_predictor.py`):
- `PAMPredictor`: ESM2 encoder + binary head (NGG vs non-NGG) + multiclass head (7 PAM classes)
- `PAMPredictorTrainer`: training loop with AdamW, BCE + CrossEntropy losses
- Already handles tokenization, batched inference, and probability output

**Extension Needed**:
- Add quantitative k_obs regression head (from HT-PAMDA data)
- Add PAM sequence input embedding for per-PAM scoring
- Add uncertainty estimation (ensemble disagreement or MC dropout)
- LOVO cross-validation for novel variant generalization measurement

## Existing Codebase Inventory (gencas9)

| Component | Path | Status | Reuse Plan |
|-----------|------|--------|------------|
| ProGen2 fine-tuned checkpoints | `models/progen2_xlarge_cas9_stage*` | 80 stages complete | Use as sequence teacher / `pi_ref` for DPO |
| AF3 evaluation pipeline | `models/af3_stage*` | 80 stages complete | Replace with ESMFold for speed; AF3 for validation |
| PAM Predictor | `src/gencas9/models/pam_predictor.py` | Working | Extend with regression head |
| RL rewards | `src/gencas9/rl/rewards.py` | Working | Extend with composite scoring |
| RL config (PPO) | `src/gencas9/rl/config.py` | Working | Adapt for GRPO |
| Token Transformer | `src/gencas9/models/token_transformer.py` | Working | Basis for student architecture |
| sgRNA Designer | `src/gencas9/sgrna/` | Complete subsystem | Direct reuse for FR-016 |
| Structure analysis | `src/gencas9/structure/` | Working | Reuse for evaluation pipeline |
| Parallel execution | `src/gencas9/parallel/` | Working | Reuse for batch oracle evaluation |
| Data loaders | `src/gencas9/data/loaders.py` | Working | Extend for new data sources |
| Domain utilities | `src/gencas9/utils/` | Working | Direct reuse |
| CRISPR Atlas data | `data/crispr_atlas/` | Available | Training data for PAM predictor |
| Reference databases | `data/reference/` | Available | Novelty computation (Hamming distance) |
