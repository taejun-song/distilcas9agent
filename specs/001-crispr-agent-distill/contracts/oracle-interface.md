# Oracle Interface Contract: CRISPR-Agent-Distill

All computational oracles implement a common interface for integration with the RL loop and evaluation pipeline.

## Base Interface

```python
class Oracle:
    def score(self, candidate) -> OracleResult: ...
    def score_batch(self, candidates: list) -> list[OracleResult]: ...

class OracleResult:
    raw_score: float          # Oracle-specific raw value
    normalized_score: float   # [0, 1] for composite scoring
    uncertainty_flag: bool    # True if out-of-distribution
    inference_time_ms: float  # Latency
    metadata: dict            # Oracle-specific details
```

## ESMFold Oracle

**Input**: amino acid sequence (str)
**Output**: pLDDT score (0-100), predicted structure coordinates

```python
class ESMFoldOracle(Oracle):
    def score(self, sequence: str) -> OracleResult:
        # Returns: raw_score = pLDDT, normalized_score = pLDDT / 100
        ...
```

## ProteinMPNN Scoring Oracle

**Input**: backbone structure (PDB or coordinates)
**Output**: designability score (negative log-likelihood)

```python
class ProteinMPNNOracle(Oracle):
    def score(self, backbone_coords: ndarray) -> OracleResult:
        # Returns: raw_score = -NLL, normalized_score = min-max over batch
        ...
```

## PAM-Activity Predictor Oracle

**Input**: Cas9 amino acid sequence
**Output**: PAM compatibility score, cleavage activity, predicted PAM

```python
class PAMActivityOracle(Oracle):
    def score(self, sequence: str) -> PAMActivityResult:
        # Returns:
        #   best_pam: str
        #   k_obs_profile: dict[str, float]  # {pam_seq: k_obs}
        #   compatibility_score: float  # [0, 1]
        #   cleavage_activity: float    # [0, 1]
        #   uncertainty_flag: bool
        ...
```

## Composite Scorer

Combines oracle results per FR-013 weighting.

```python
class CompositeScorer:
    def score(self, candidate_seq: str, backbone: ndarray, ref_db: list[str]) -> float:
        functional = 0.5 * (0.6 * pam_oracle.cleavage_activity + 0.4 * pam_oracle.compatibility)
        structural = 0.3 * (esmfold_oracle.normalized_score)
        novelty    = 0.2 * min(hamming_distance(candidate_seq, ref_db), 400) / 400
        return functional + structural + novelty
```
