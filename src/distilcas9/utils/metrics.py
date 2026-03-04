"""Core metrics: Hamming distance, TM-score, diversity, and sequence validation.

All functions operate on plain strings or numpy arrays — no model dependencies.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Hamming distance
# ---------------------------------------------------------------------------


def hamming_distance(seq_a: str, seq_b: str) -> int:
    """Compute Hamming distance between two equal-length sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError(
            f"Sequences must have equal length: {len(seq_a)} vs {len(seq_b)}"
        )
    return sum(a != b for a, b in zip(seq_a, seq_b))


def min_hamming_to_reference(query: str, references: Sequence[str]) -> int:
    """Return minimum Hamming distance from *query* to any reference.

    If lengths differ, the shorter sequence is padded conceptually
    (all mismatches in the tail).
    """
    if not references:
        return len(query)
    best = len(query)
    for ref in references:
        min_len = min(len(query), len(ref))
        dist = sum(query[i] != ref[i] for i in range(min_len))
        dist += abs(len(query) - len(ref))
        best = min(best, dist)
    return best


# ---------------------------------------------------------------------------
# Batch diversity
# ---------------------------------------------------------------------------


def pairwise_hamming_matrix(sequences: Sequence[str]) -> np.ndarray:
    """Compute NxN pairwise Hamming distance matrix."""
    n = len(sequences)
    mat = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming_distance(sequences[i], sequences[j])
            mat[i, j] = d
            mat[j, i] = d
    return mat


def batch_diversity(sequences: Sequence[str]) -> float:
    """Mean pairwise Hamming distance, normalized by sequence length.

    Returns a value in [0, 1] where 1 = maximally diverse.
    """
    if len(sequences) < 2:
        return 0.0
    seq_len = len(sequences[0])
    if seq_len == 0:
        return 0.0
    mat = pairwise_hamming_matrix(sequences)
    n = len(sequences)
    total = mat.sum() / 2
    pairs = n * (n - 1) / 2
    return float(total / pairs / seq_len)


def effective_sequence_count(sequences: Sequence[str]) -> float:
    """Shannon-entropy-based effective count of unique sequences.

    Uses frequency of unique sequences to compute exp(H).
    """
    if not sequences:
        return 0.0
    n = len(sequences)
    unique_counts: dict[str, int] = {}
    for s in sequences:
        unique_counts[s] = unique_counts.get(s, 0) + 1
    entropy = 0.0
    for count in unique_counts.values():
        p = count / n
        if p > 0:
            entropy -= p * math.log(p)
    return math.exp(entropy)


# ---------------------------------------------------------------------------
# TM-score (wrapper — calls external TMalign if available)
# ---------------------------------------------------------------------------


def tm_score(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> float:
    """Compute approximate TM-score between two CA-trace coordinate arrays.

    Uses the Kabsch-aligned RMSD-based TM-score approximation.
    *coords_a* and *coords_b* are (L, 3) arrays of CA positions.
    """
    if coords_a.shape != coords_b.shape:
        raise ValueError("Coordinate arrays must have the same shape")
    length = coords_a.shape[0]
    if length == 0:
        return 0.0

    d0 = 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8
    if d0 < 0.5:
        d0 = 0.5

    # Kabsch alignment
    centroid_a = coords_a.mean(axis=0)
    centroid_b = coords_b.mean(axis=0)
    ca = coords_a - centroid_a
    cb = coords_b - centroid_b

    h = ca.T @ cb
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    sign_matrix = np.diag([1.0, 1.0, np.sign(d)])
    rotation = vt.T @ sign_matrix @ u.T

    aligned = (ca @ rotation.T)
    dist_sq = ((aligned - cb) ** 2).sum(axis=1)

    scores = 1.0 / (1.0 + dist_sq / (d0 ** 2))
    return float(scores.mean())


# ---------------------------------------------------------------------------
# Sequence validation
# ---------------------------------------------------------------------------

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def sequence_validity(sequence: str) -> float:
    """Fraction of valid standard amino acid characters in *sequence*."""
    if not sequence:
        return 0.0
    valid = sum(1 for c in sequence.upper() if c in VALID_AMINO_ACIDS)
    return valid / len(sequence)


def is_valid_sequence(sequence: str, min_validity: float = 1.0) -> bool:
    """Check whether *sequence* meets the minimum validity threshold."""
    return sequence_validity(sequence) >= min_validity
