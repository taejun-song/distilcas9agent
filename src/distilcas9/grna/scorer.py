"""Guide RNA scoring: on-target, off-target, and combined activity.

Adapted from gencas9 sgrna scoring modules. Provides both
rule-based and model-based scoring for novel Cas9 variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from distilcas9.grna.designer import sgRNA, _reverse_complement
from distilcas9.utils.logging import get_logger

logger = get_logger("grna.scorer")


@dataclass
class ScoringResult:
    """Combined scoring result for a guide RNA."""

    on_target_score: float
    off_target_score: float
    combined_score: float
    specificity: float
    gc_content: float
    has_poly_t: bool
    mfe: float
    accessibility: float
    details: dict


def rule_based_on_target(grna: sgRNA) -> float:
    """Rule-based on-target scoring using established design rules.

    Incorporates:
      - Position-dependent nucleotide preferences (Rule Set 2)
      - GC content in seed region (positions 1-12)
      - Spacer accessibility
      - Thermodynamic stability
    """
    spacer = grna.spacer.upper()
    if len(spacer) != 20:
        return 0.0

    score = 0.5  # base score

    # Seed region GC (positions 1-12 from PAM-proximal end)
    seed = spacer[-12:]
    seed_gc = sum(1 for c in seed if c in "GC") / 12
    if 0.4 <= seed_gc <= 0.7:
        score += 0.1

    # Position 20 (PAM-proximal): prefer G
    if spacer[-1] == "G":
        score += 0.05

    # Position 16: prefer U (T in DNA terms)
    if spacer[-16 + 20 - 1] == "U":
        score += 0.03

    # GC content overall
    gc = grna.gc_content
    if 0.4 <= gc <= 0.6:
        score += 0.1
    elif 0.3 <= gc <= 0.7:
        score += 0.05

    # Poly-T penalty
    if grna.has_poly_t(4):
        score -= 0.15

    # Accessibility bonus
    score += 0.1 * grna.spacer_accessibility

    # MFE stability
    if grna.mfe < -25.0:
        score += 0.07
    elif grna.mfe < -20.0:
        score += 0.03

    return max(0.0, min(1.0, score))


def off_target_heuristic(
    spacer: str,
    genome_sequence: Optional[str] = None,
    max_mismatches: int = 3,
) -> float:
    """Estimate off-target score based on spacer composition.

    Higher scores indicate fewer expected off-targets (more specific).

    Without a genome reference, uses sequence complexity heuristics:
      - Unique k-mer composition
      - GC balance
      - Absence of repetitive motifs
    """
    spacer = spacer.upper()
    n = len(spacer)
    if n == 0:
        return 0.0

    # If genome provided, count approximate matches
    if genome_sequence is not None:
        return _genome_off_target(spacer, genome_sequence, max_mismatches)

    # Heuristic: unique 4-mers as proxy for specificity
    kmers_4 = set()
    for i in range(n - 3):
        kmers_4.add(spacer[i:i + 4])
    kmer_diversity = len(kmers_4) / max(n - 3, 1)

    # GC balance (extreme GC → more off-targets)
    gc = sum(1 for c in spacer if c in "GC") / n
    gc_penalty = abs(gc - 0.5) * 0.4

    # Repetitive motif check
    repeat_penalty = 0.0
    for k in range(2, 5):
        for i in range(n - k):
            motif = spacer[i:i + k]
            if spacer.count(motif) > 2:
                repeat_penalty += 0.05
                break

    score = 0.5 + 0.3 * kmer_diversity - gc_penalty - repeat_penalty
    return max(0.0, min(1.0, score))


def _genome_off_target(
    spacer: str,
    genome: str,
    max_mismatches: int,
) -> float:
    """Count approximate off-target sites in a genome sequence.

    Uses sliding window with mismatch counting.
    Returns specificity score (1.0 = no off-targets).
    """
    spacer = spacer.upper().replace("U", "T")  # DNA form
    genome = genome.upper()
    n = len(spacer)

    # Check both strands
    off_target_count = 0
    for seq in [genome, _reverse_complement(genome)]:
        for i in range(len(seq) - n + 1):
            window = seq[i:i + n]
            mismatches = sum(1 for a, b in zip(spacer, window) if a != b)
            if mismatches <= max_mismatches:
                off_target_count += 1

    # Subtract the on-target site
    off_target_count = max(0, off_target_count - 1)

    # Convert to score (fewer off-targets = higher score)
    if off_target_count == 0:
        return 1.0
    elif off_target_count <= 3:
        return 0.8
    elif off_target_count <= 10:
        return 0.5
    elif off_target_count <= 50:
        return 0.2
    return 0.05


class GRNAScorer:
    """Score guide RNAs with combined on-target and off-target metrics.

    Combines rule-based scoring with optional protein-conditioned
    scoring for novel Cas9 variants.
    """

    def __init__(
        self,
        on_target_weight: float = 0.6,
        off_target_weight: float = 0.4,
    ) -> None:
        self.on_target_weight = on_target_weight
        self.off_target_weight = off_target_weight

    def score(
        self,
        grna: sgRNA,
        genome_sequence: Optional[str] = None,
    ) -> ScoringResult:
        """Score a single guide RNA.

        Args:
            grna: the guide RNA to score.
            genome_sequence: optional genome for off-target analysis.

        Returns:
            ScoringResult with all metrics.
        """
        on_target = rule_based_on_target(grna)
        off_target = off_target_heuristic(
            grna.spacer, genome_sequence,
        )

        combined = (
            self.on_target_weight * on_target
            + self.off_target_weight * off_target
        )

        return ScoringResult(
            on_target_score=on_target,
            off_target_score=off_target,
            combined_score=combined,
            specificity=off_target,
            gc_content=grna.gc_content,
            has_poly_t=grna.has_poly_t(4),
            mfe=grna.mfe,
            accessibility=grna.spacer_accessibility,
            details={
                "seed_gc": sum(
                    1 for c in grna.spacer[-12:] if c in "GC"
                ) / 12 if len(grna.spacer) >= 12 else 0.0,
            },
        )

    def score_batch(
        self,
        grnas: list[sgRNA],
        genome_sequence: Optional[str] = None,
    ) -> list[ScoringResult]:
        """Score a batch of guide RNAs."""
        return [self.score(g, genome_sequence) for g in grnas]

    def rank(
        self,
        grnas: list[sgRNA],
        genome_sequence: Optional[str] = None,
    ) -> list[tuple[sgRNA, ScoringResult]]:
        """Score and rank guide RNAs by combined score (descending)."""
        scored = [(g, self.score(g, genome_sequence)) for g in grnas]
        scored.sort(key=lambda x: x[1].combined_score, reverse=True)
        return scored
