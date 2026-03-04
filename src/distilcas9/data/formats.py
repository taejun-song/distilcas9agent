"""Data format I/O: PDB reader/writer, FASTA reader/writer, JSON metadata.

Lightweight wrappers with no heavy dependencies beyond BioPython.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# FASTA
# ---------------------------------------------------------------------------


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read FASTA file, returning list of (header, sequence) pairs."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_parts)))
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)
    if header is not None:
        records.append((header, "".join(seq_parts)))
    return records


def write_fasta(
    records: list[tuple[str, str]],
    path: str | Path,
    line_width: int = 80,
) -> None:
    """Write (header, sequence) pairs to a FASTA file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), line_width):
                f.write(seq[i : i + line_width] + "\n")


# ---------------------------------------------------------------------------
# PDB (backbone: N, CA, C, O)
# ---------------------------------------------------------------------------

_ATOM_NAMES = ["N", "CA", "C", "O"]


def read_pdb_backbone(path: str | Path) -> np.ndarray:
    """Read backbone atoms (N, CA, C, O) from a PDB file.

    Returns ndarray of shape (L, 4, 3) where L = number of residues.
    """
    residues: dict[int, dict[str, list[float]]] = {}
    with open(path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in _ATOM_NAMES:
                continue
            res_seq = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if res_seq not in residues:
                residues[res_seq] = {}
            residues[res_seq][atom_name] = [x, y, z]

    sorted_keys = sorted(residues.keys())
    coords = np.zeros((len(sorted_keys), 4, 3), dtype=np.float32)
    for i, rk in enumerate(sorted_keys):
        for j, aname in enumerate(_ATOM_NAMES):
            if aname in residues[rk]:
                coords[i, j] = residues[rk][aname]
    return coords


def write_pdb_backbone(
    coords: np.ndarray,
    path: str | Path,
    chain_id: str = "A",
    sequence: str | None = None,
) -> None:
    """Write backbone coordinates to a PDB file.

    *coords* has shape (L, 4, 3) for atoms N, CA, C, O.
    """
    THREE_LETTER = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_res = coords.shape[0]
    atom_serial = 1
    with open(path, "w") as f:
        for i in range(n_res):
            resname = "ALA"
            if sequence and i < len(sequence):
                resname = THREE_LETTER.get(sequence[i].upper(), "UNK")
            res_seq = i + 1
            for j, aname in enumerate(_ATOM_NAMES):
                x, y, z = coords[i, j]
                f.write(
                    f"ATOM  {atom_serial:5d}  {aname:<3s} {resname:>3s} "
                    f"{chain_id}{res_seq:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00  0.00           {aname[0]:>2s}\n"
                )
                atom_serial += 1
        f.write("END\n")


# ---------------------------------------------------------------------------
# JSON metadata
# ---------------------------------------------------------------------------


def read_json(path: str | Path) -> dict[str, Any]:
    """Load JSON metadata file."""
    return json.loads(Path(path).read_text())


def write_json(data: dict[str, Any], path: str | Path) -> None:
    """Write metadata to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


# ---------------------------------------------------------------------------
# CSV (scores)
# ---------------------------------------------------------------------------


def write_scores_csv(
    records: list[dict[str, Any]],
    path: str | Path,
) -> None:
    """Write a list of score dictionaries to CSV."""
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(records[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for rec in records:
            f.write(",".join(str(rec.get(k, "")) for k in keys) + "\n")
