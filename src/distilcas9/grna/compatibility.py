"""Cas9-gRNA compatibility checker.

Analyzes structural and functional compatibility between a novel
Cas9 variant and guide RNA scaffolds. Based on bridge helix arginine
conservation, binding interface contacts, and scaffold stability.

Adapted from gencas9 sgrna/compatibility.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from distilcas9.utils.logging import get_logger

logger = get_logger("grna.compatibility")


# SpCas9 bridge helix arginine positions and their functional roles
BRIDGE_HELIX_ARGININES: dict[int, dict] = {
    63: {"contact": "phosphate_backbone", "importance": "critical"},
    66: {"contact": "phosphate_backbone", "importance": "high"},
    70: {"contact": "salt_bridges", "importance": "critical"},
    71: {"contact": "phosphate_backbone", "importance": "moderate"},
    74: {"contact": "salt_bridges", "importance": "high"},
    78: {"contact": "phosphate_backbone", "importance": "moderate"},
}

IMPORTANCE_WEIGHTS = {"critical": 1.0, "high": 0.7, "moderate": 0.4}

# SpCas9 REC1 binding interface contacts
REC1_CONTACTS: dict[int, dict] = {
    165: {"type": "R", "role": "spacer_contact"},
    403: {"type": "R", "role": "spacer_contact"},
    510: {"type": "K", "role": "scaffold_contact"},
    515: {"type": "Y", "role": "scaffold_contact"},
    661: {"type": "R", "role": "spacer_scaffold_junction"},
}


@dataclass
class CompatibilityResult:
    """Result of Cas9-gRNA compatibility analysis."""

    cas9_id: str
    scaffold_id: str
    bridge_helix_score: float = 0.0
    binding_interface_score: float = 0.0
    structural_stability_score: float = 0.0
    steric_compatibility_score: float = 0.0
    total_score: float = 0.0
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "cas9_id": self.cas9_id,
            "scaffold_id": self.scaffold_id,
            "bridge_helix_score": f"{self.bridge_helix_score:.2f}",
            "binding_interface_score": f"{self.binding_interface_score:.2f}",
            "structural_stability_score": f"{self.structural_stability_score:.2f}",
            "steric_compatibility_score": f"{self.steric_compatibility_score:.2f}",
            "total_score": f"{self.total_score:.2f}",
            "issues": self.issues,
            "suggestions": self.suggestions,
        }


class CompatibilityAnalyzer:
    """Analyze compatibility between a Cas9 variant and gRNA scaffold.

    Scoring components (0-1 each, weighted):
      - Bridge helix: arginine conservation at critical positions (40%)
      - Binding interface: REC1 contact residue conservation (30%)
      - Structural stability: scaffold MFE check (20%)
      - Steric: sequence length compatibility (10%)
    """

    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.weights = weights or {
            "bridge_helix": 0.4,
            "binding_interface": 0.3,
            "structural_stability": 0.2,
            "steric": 0.1,
        }

    def analyze_bridge_helix(
        self,
        sequence: str,
    ) -> tuple[float, list[str]]:
        """Score bridge helix arginine conservation.

        Checks whether key arginine positions in the bridge helix
        are conserved in the novel Cas9 variant.
        """
        issues = []
        total_weight = 0.0
        conserved_weight = 0.0

        for pos, info in BRIDGE_HELIX_ARGININES.items():
            w = IMPORTANCE_WEIGHTS[info["importance"]]
            total_weight += w

            if pos < len(sequence):
                aa = sequence[pos]
                if aa == "R":
                    conserved_weight += w
                elif aa == "K":
                    # Lysine is a partial substitute for arginine
                    conserved_weight += w * 0.5
                    issues.append(
                        f"Position {pos}: R→K substitution "
                        f"({info['importance']} {info['contact']})"
                    )
                else:
                    issues.append(
                        f"Position {pos}: R→{aa} lost "
                        f"({info['importance']} {info['contact']})"
                    )
            else:
                issues.append(f"Position {pos}: sequence too short")

        score = conserved_weight / max(total_weight, 1e-8)
        return score, issues

    def analyze_binding_interface(
        self,
        sequence: str,
    ) -> tuple[float, list[str]]:
        """Score REC1 binding interface contact conservation."""
        issues = []
        total = len(REC1_CONTACTS)
        conserved = 0

        for pos, info in REC1_CONTACTS.items():
            expected_aa = info["type"]
            if pos < len(sequence):
                actual_aa = sequence[pos]
                if actual_aa == expected_aa:
                    conserved += 1
                else:
                    # Check for conservative substitutions
                    conservative = {
                        "R": {"K", "H"},
                        "K": {"R", "H"},
                        "Y": {"F", "W"},
                    }
                    if actual_aa in conservative.get(expected_aa, set()):
                        conserved += 0.5
                        issues.append(
                            f"Position {pos}: {expected_aa}→{actual_aa} "
                            f"(conservative, {info['role']})"
                        )
                    else:
                        issues.append(
                            f"Position {pos}: {expected_aa}→{actual_aa} "
                            f"(non-conservative, {info['role']})"
                        )

        return conserved / max(total, 1), issues

    def analyze_structural_stability(
        self,
        scaffold_mfe: float,
    ) -> tuple[float, list[str]]:
        """Score scaffold structural stability based on MFE.

        Ideal MFE for functional scaffold: < -25 kcal/mol.
        Acceptable: < -20 kcal/mol.
        """
        issues = []

        if scaffold_mfe < -30.0:
            score = 1.0
        elif scaffold_mfe < -25.0:
            score = 0.8
        elif scaffold_mfe < -20.0:
            score = 0.5
            issues.append(f"Marginal scaffold stability (MFE={scaffold_mfe:.1f})")
        elif scaffold_mfe < -15.0:
            score = 0.2
            issues.append(f"Low scaffold stability (MFE={scaffold_mfe:.1f})")
        else:
            score = 0.0
            issues.append(f"Unstable scaffold (MFE={scaffold_mfe:.1f})")

        return score, issues

    def analyze_steric_compatibility(
        self,
        sequence: str,
    ) -> tuple[float, list[str]]:
        """Score steric compatibility based on protein size.

        SpCas9 is ~1,368 aa. Variants 70%-130% of this size are
        expected to be compatible with standard scaffolds.
        """
        issues = []
        spcas9_len = 1368
        ratio = len(sequence) / spcas9_len

        if 0.7 <= ratio <= 1.3:
            score = 1.0
        elif 0.5 <= ratio <= 1.5:
            score = 0.6
            issues.append(
                f"Variant size ({len(sequence)} aa) differs significantly "
                f"from SpCas9 ({spcas9_len} aa)"
            )
        else:
            score = 0.2
            issues.append(
                f"Extreme size difference ({len(sequence)} aa vs "
                f"SpCas9 {spcas9_len} aa) — scaffold may not fit"
            )

        return score, issues

    def analyze(
        self,
        cas9_id: str,
        cas9_sequence: str,
        scaffold_id: str = "spcas9",
        scaffold_mfe: float = -25.0,
    ) -> CompatibilityResult:
        """Run complete compatibility analysis.

        Args:
            cas9_id: identifier for the Cas9 variant.
            cas9_sequence: amino acid sequence.
            scaffold_id: guide RNA scaffold identifier.
            scaffold_mfe: minimum free energy of the scaffold.

        Returns:
            CompatibilityResult with per-component scores.
        """
        bh_score, bh_issues = self.analyze_bridge_helix(cas9_sequence)
        bi_score, bi_issues = self.analyze_binding_interface(cas9_sequence)
        ss_score, ss_issues = self.analyze_structural_stability(scaffold_mfe)
        sc_score, sc_issues = self.analyze_steric_compatibility(cas9_sequence)

        all_issues = bh_issues + bi_issues + ss_issues + sc_issues

        total = (
            self.weights["bridge_helix"] * bh_score
            + self.weights["binding_interface"] * bi_score
            + self.weights["structural_stability"] * ss_score
            + self.weights["steric"] * sc_score
        ) * 100  # scale to 0-100

        # Generate suggestions
        suggestions = []
        if bh_score < 0.5:
            suggestions.append(
                "Consider engineering arginine residues at bridge helix positions"
            )
        if bi_score < 0.5:
            suggestions.append(
                "Binding interface divergent — may need scaffold re-engineering"
            )
        if ss_score < 0.5:
            suggestions.append(
                "Scaffold unstable — try alternative scaffold or optimize structure"
            )
        if sc_score < 0.5:
            suggestions.append(
                "Size incompatible — consider compact scaffold variants"
            )

        result = CompatibilityResult(
            cas9_id=cas9_id,
            scaffold_id=scaffold_id,
            bridge_helix_score=bh_score,
            binding_interface_score=bi_score,
            structural_stability_score=ss_score,
            steric_compatibility_score=sc_score,
            total_score=total,
            issues=all_issues,
            suggestions=suggestions,
        )

        logger.info(
            "Compatibility %s ↔ %s: total=%.1f (BH=%.2f BI=%.2f SS=%.2f SC=%.2f)",
            cas9_id, scaffold_id, total, bh_score, bi_score, ss_score, sc_score,
        )

        return result


def compatibility_score(
    cas9_sequence: str,
    scaffold_mfe: float = -25.0,
) -> float:
    """Quick compatibility score (0-100) for a Cas9 variant."""
    analyzer = CompatibilityAnalyzer()
    result = analyzer.analyze("query", cas9_sequence, scaffold_mfe=scaffold_mfe)
    return result.total_score
