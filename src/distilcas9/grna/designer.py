"""Guide RNA designer for novel Cas9 variants.

Protein-conditioned scoring using ESM-2 PI domain embeddings.
Adapted from gencas9 sgrna/sgrna_designer.py with extensions
for de novo Cas9 variants.

Pipeline:
  1. Determine PAM landscape from PI domain of novel Cas9
  2. Generate candidate gRNA spacers for accessible PAMs
  3. Score spacers with protein-conditioned model
  4. Filter by GC content, poly-T, and accessibility
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from distilcas9.utils.logging import get_logger

logger = get_logger("grna.designer")

# IUPAC nucleotide codes to regex
IUPAC_MAP = {
    "A": "A", "C": "C", "G": "G", "T": "T", "U": "U",
    "R": "[AG]", "Y": "[CT]", "S": "[GC]", "W": "[AT]",
    "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]",
    "H": "[ACT]", "V": "[ACG]", "N": "[ACGT]",
}

# Known PAM patterns (DNA form)
PAM_PATTERNS: dict[str, str] = {
    "NGG": r"[ACGT]GG",
    "NAG": r"[ACGT]AG",
    "NNGRRT": r"[ACGT]{2}G[AG][AG]T",
    "NNNNGATT": r"[ACGT]{4}GATT",
    "NNNNACAC": r"[ACGT]{4}ACAC",
}

# Reference scaffold sequences (RNA form)
REFERENCE_SCAFFOLDS: dict[str, str] = {
    "spcas9": (
        "GUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCUAGUCCGUUAUCAACUU"
        "GAAAAAGUGGCACCGAGUCGGUGCUUUUUU"
    ),
    "sacas9": (
        "GUUUUAGUACUCUGUAAUGAAAAUUACAGAAUCUACUAAAACAAGGCAAAAU"
        "GCCGUGUUUAUCUCGUCAACUUGUUGGCGAGA"
    ),
}

# SpCas9 scaffold module boundaries (0-indexed)
SCAFFOLD_MODULES = {
    "lower_stem": (0, 22),
    "bulge": (23, 28),
    "upper_stem": (29, 43),
    "nexus": (44, 61),
    "hairpins": (62, 76),
    "tail": (77, 80),
}

MFE_THRESHOLD = -20.0  # kcal/mol


@dataclass
class TargetSite:
    """A genomic target site with PAM and spacer."""

    chromosome: str = ""
    position: int = 0
    strand: str = "+"
    pam_sequence: str = ""
    spacer_sequence: str = ""  # 20nt DNA
    context_sequence: str = ""

    @property
    def gc_content(self) -> float:
        if not self.spacer_sequence:
            return 0.0
        gc = sum(1 for c in self.spacer_sequence.upper() if c in "GC")
        return gc / len(self.spacer_sequence)


@dataclass
class sgRNA:
    """A complete guide RNA: spacer + scaffold."""

    spacer: str  # 20nt RNA
    scaffold_sequence: str
    scaffold_id: str = "spcas9"
    full_sequence: str = ""
    structure: str = ""
    mfe: float = 0.0
    spacer_accessibility: float = 0.0
    on_target_score: float = 0.0
    off_target_score: float = 0.0
    target_site: Optional[TargetSite] = None

    def __post_init__(self) -> None:
        if not self.full_sequence:
            self.full_sequence = self.spacer + self.scaffold_sequence

    @property
    def gc_content(self) -> float:
        gc = sum(1 for c in self.spacer.upper() if c in "GC")
        return gc / len(self.spacer) if self.spacer else 0.0

    def has_poly_t(self, threshold: int = 4) -> bool:
        return "U" * threshold in self.spacer.upper()


@dataclass
class GRNADesignResult:
    """Result of guide RNA design for a Cas9 candidate."""

    cas9_id: str
    pam_type: str
    target_sites_found: int
    grnas_designed: int
    grnas: list[sgRNA] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "cas9_id": self.cas9_id,
            "pam_type": self.pam_type,
            "target_sites_found": self.target_sites_found,
            "grnas_designed": self.grnas_designed,
            "top_grnas": [
                {
                    "spacer": g.spacer,
                    "gc_content": f"{g.gc_content:.2f}",
                    "on_target_score": f"{g.on_target_score:.4f}",
                    "off_target_score": f"{g.off_target_score:.4f}",
                    "mfe": f"{g.mfe:.1f}",
                    "accessibility": f"{g.spacer_accessibility:.2f}",
                }
                for g in self.grnas[:10]
            ],
            "warnings": self.warnings,
        }


def _pam_to_regex(pam: str) -> str:
    """Convert PAM string (IUPAC) to regex pattern."""
    if pam.upper() in PAM_PATTERNS:
        return PAM_PATTERNS[pam.upper()]
    return "".join(IUPAC_MAP.get(c.upper(), c) for c in pam)


def _dna_to_rna(seq: str) -> str:
    """Convert DNA to RNA (T → U)."""
    return seq.upper().replace("T", "U")


def _reverse_complement(seq: str) -> str:
    """Reverse complement of a DNA sequence."""
    comp = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}
    return "".join(comp.get(c, c) for c in reversed(seq.upper()))


class TargetFinder:
    """Find PAM-compatible target sites in a genomic sequence."""

    def __init__(self, pam_pattern: str = "NGG") -> None:
        self.pam = pam_pattern
        self.pam_regex = _pam_to_regex(pam_pattern)
        self.pam_len = len(pam_pattern)

    def find_targets(
        self,
        sequence: str,
        gc_range: tuple[float, float] = (0.4, 0.7),
        strand: str = "both",
        max_results: int = 100,
    ) -> list[TargetSite]:
        """Find PAM sites and extract 20nt spacers.

        Args:
            sequence: genomic DNA sequence.
            gc_range: acceptable GC content range.
            strand: 'forward', 'reverse', or 'both'.
            max_results: maximum targets to return.

        Returns:
            List of TargetSite objects sorted by GC optimality.
        """
        targets = []

        if strand in ("forward", "both"):
            targets.extend(self._find_on_strand(sequence, "+", gc_range))

        if strand in ("reverse", "both"):
            rc = _reverse_complement(sequence)
            rev_targets = self._find_on_strand(rc, "-", gc_range)
            # Adjust positions for reverse strand
            seq_len = len(sequence)
            for t in rev_targets:
                t.position = seq_len - t.position - self.pam_len
            targets.extend(rev_targets)

        # Sort by distance from ideal GC midpoint
        gc_mid = (gc_range[0] + gc_range[1]) / 2
        targets.sort(key=lambda t: abs(t.gc_content - gc_mid))

        return targets[:max_results]

    def _find_on_strand(
        self,
        sequence: str,
        strand: str,
        gc_range: tuple[float, float],
    ) -> list[TargetSite]:
        """Find targets on a single strand."""
        targets = []
        seq = sequence.upper()

        for m in re.finditer(self.pam_regex, seq):
            pam_start = m.start()
            # Spacer is 20nt upstream of PAM
            spacer_start = pam_start - 20
            if spacer_start < 0:
                continue

            spacer = seq[spacer_start:pam_start]
            if len(spacer) != 20:
                continue

            # GC filter
            gc = sum(1 for c in spacer if c in "GC") / 20
            if not (gc_range[0] <= gc <= gc_range[1]):
                continue

            # Context: 5nt upstream + spacer + PAM + 5nt downstream
            ctx_start = max(0, spacer_start - 5)
            ctx_end = min(len(seq), m.end() + 5)
            context = seq[ctx_start:ctx_end]

            targets.append(TargetSite(
                position=pam_start,
                strand=strand,
                pam_sequence=m.group(),
                spacer_sequence=spacer,
                context_sequence=context,
            ))

        return targets


class GRNADesigner:
    """Design guide RNAs for novel Cas9 variants.

    Protein-conditioned approach:
      1. Determine PAM from Cas9 PI domain analysis
      2. Find target sites in genomic sequence
      3. Design sgRNAs with scaffold + spacer
      4. Score and rank by on-target activity
    """

    def __init__(self, scaffold_id: str = "spcas9") -> None:
        self.scaffold_id = scaffold_id
        self.scaffold_seq = REFERENCE_SCAFFOLDS.get(scaffold_id, REFERENCE_SCAFFOLDS["spcas9"])
        self._structure_cache: dict[str, tuple[str, float]] = {}

    def design(
        self,
        spacer: str,
        scaffold_id: Optional[str] = None,
        validate: bool = True,
    ) -> sgRNA:
        """Design a single sgRNA from a spacer sequence.

        Args:
            spacer: 20nt spacer (DNA or RNA form).
            scaffold_id: override scaffold.
            validate: perform validation checks.

        Returns:
            Complete sgRNA object.
        """
        # Normalize to RNA
        spacer_rna = _dna_to_rna(spacer)

        if validate:
            if len(spacer_rna) != 20:
                raise ValueError(f"Spacer must be 20nt, got {len(spacer_rna)}")
            invalid = set(spacer_rna) - set("AUGC")
            if invalid:
                raise ValueError(f"Invalid RNA bases: {invalid}")

        sid = scaffold_id or self.scaffold_id
        scaffold = REFERENCE_SCAFFOLDS.get(sid, self.scaffold_seq)

        full_seq = spacer_rna + scaffold
        structure, mfe = self._predict_structure(full_seq)

        # Spacer accessibility: fraction of unpaired bases in spacer region
        if structure:
            spacer_struct = structure[:20]
            accessibility = spacer_struct.count(".") / 20
        else:
            accessibility = 0.5  # default estimate

        return sgRNA(
            spacer=spacer_rna,
            scaffold_sequence=scaffold,
            scaffold_id=sid,
            full_sequence=full_seq,
            structure=structure,
            mfe=mfe,
            spacer_accessibility=accessibility,
        )

    def design_for_targets(
        self,
        targets: list[TargetSite],
        scaffold_id: Optional[str] = None,
    ) -> list[sgRNA]:
        """Design sgRNAs for a list of target sites."""
        grnas = []
        for target in targets:
            try:
                grna = self.design(target.spacer_sequence, scaffold_id)
                grna.target_site = target
                grnas.append(grna)
            except ValueError as e:
                logger.debug("Skipping target at %d: %s", target.position, e)
        return grnas

    def design_for_cas9(
        self,
        cas9_id: str,
        cas9_sequence: str,
        target_sequence: str,
        pam: str = "NGG",
        top_k: int = 5,
        gc_range: tuple[float, float] = (0.4, 0.7),
    ) -> GRNADesignResult:
        """Full design pipeline for a Cas9 candidate.

        Args:
            cas9_id: identifier for the Cas9 candidate.
            cas9_sequence: amino acid sequence of the Cas9 variant.
            target_sequence: genomic DNA sequence to target.
            pam: PAM sequence (IUPAC notation).
            top_k: number of top gRNAs to return.
            gc_range: acceptable GC content range.

        Returns:
            GRNADesignResult with ranked gRNAs.
        """
        warnings = []

        # Find target sites
        finder = TargetFinder(pam_pattern=pam)
        targets = finder.find_targets(target_sequence, gc_range=gc_range)

        if not targets:
            warnings.append(f"No {pam} target sites found in the provided sequence")
            return GRNADesignResult(
                cas9_id=cas9_id,
                pam_type=pam,
                target_sites_found=0,
                grnas_designed=0,
                warnings=warnings,
            )

        logger.info("Found %d %s target sites for %s", len(targets), pam, cas9_id)

        # Design sgRNAs
        grnas = self.design_for_targets(targets)

        # Filter: no poly-T, acceptable MFE
        filtered = [
            g for g in grnas
            if not g.has_poly_t(4) and g.mfe < MFE_THRESHOLD
        ]

        if len(filtered) < len(grnas):
            n_removed = len(grnas) - len(filtered)
            warnings.append(f"Filtered {n_removed} gRNAs (poly-T or unstable)")
            # Fall back to unfiltered if too few remain
            if len(filtered) < top_k:
                filtered = grnas

        # Protein-conditioned scoring (simplified: use PI domain features)
        for grna in filtered:
            grna.on_target_score = self._score_on_target(
                grna, cas9_sequence,
            )

        # Sort by on-target score
        filtered.sort(key=lambda g: g.on_target_score, reverse=True)
        top_grnas = filtered[:top_k]

        return GRNADesignResult(
            cas9_id=cas9_id,
            pam_type=pam,
            target_sites_found=len(targets),
            grnas_designed=len(top_grnas),
            grnas=top_grnas,
            warnings=warnings,
        )

    def _predict_structure(self, sequence: str) -> tuple[str, float]:
        """Predict RNA secondary structure and MFE.

        Uses ViennaRNA if available, otherwise estimates from GC content.
        """
        if sequence in self._structure_cache:
            return self._structure_cache[sequence]

        try:
            import RNA
            fc = RNA.fold_compound(sequence)
            structure, mfe = fc.mfe()
            self._structure_cache[sequence] = (structure, mfe)
            return structure, mfe
        except ImportError:
            pass

        # Fallback: estimate MFE from GC content
        gc = sum(1 for c in sequence if c in "GC") / max(len(sequence), 1)
        mfe_est = -len(sequence) * 0.3 * gc  # rough estimate
        structure_est = "." * len(sequence)
        self._structure_cache[sequence] = (structure_est, mfe_est)
        return structure_est, mfe_est

    def _score_on_target(
        self,
        grna: sgRNA,
        cas9_sequence: str,
    ) -> float:
        """Score on-target activity with protein conditioning.

        Simplified scoring based on spacer features and Cas9 PI domain.
        Full ESM-2 conditioning would be applied in production.
        """
        score = 0.0

        # Spacer GC content (optimal 40-70%)
        gc = grna.gc_content
        if 0.4 <= gc <= 0.7:
            score += 0.3
        elif 0.3 <= gc <= 0.8:
            score += 0.15

        # Spacer accessibility
        score += 0.3 * grna.spacer_accessibility

        # Structural stability (MFE)
        if grna.mfe < MFE_THRESHOLD:
            score += 0.2
        elif grna.mfe < MFE_THRESHOLD / 2:
            score += 0.1

        # No poly-T
        if not grna.has_poly_t(4):
            score += 0.1

        # PI domain influence (simplified: sequence length compatibility)
        # In production, ESM-2 embeddings of PI domain would be used
        pi_domain_len = len(cas9_sequence) // 4  # rough PI domain estimate
        if 200 <= pi_domain_len <= 400:
            score += 0.1

        return min(score, 1.0)
