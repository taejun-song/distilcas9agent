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


def read_mmcif_backbone(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read backbone atoms (N, CA, C, O) and per-residue pLDDT from an mmCIF file.

    Parses ``_atom_site`` loop lines, extracts N/CA/C/O coords grouped by
    ``label_seq_id``, and computes per-residue pLDDT as the mean B-factor
    (``B_iso_or_equiv``) of all atoms in that residue.

    Returns:
        coords: ndarray of shape (L, 4, 3) — backbone atom positions.
        plddt: ndarray of shape (L,) — per-residue pLDDT scores.
    """
    # Column indices in the _atom_site loop (standard AF3 mmCIF order)
    # We parse the header to find column positions dynamically.
    col_map: dict[str, int] = {}
    in_atom_site = False
    col_idx = 0
    atom_lines: list[list[str]] = []

    with open(path) as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("_atom_site."):
                in_atom_site = True
                field = stripped.split(".")[1].split()[0]
                col_map[field] = col_idx
                col_idx += 1
                continue
            if in_atom_site:
                if stripped.startswith("_") or stripped.startswith("#") or stripped == "":
                    if atom_lines:
                        break
                    in_atom_site = False
                    continue
                if stripped.startswith("loop_"):
                    if atom_lines:
                        break
                    continue
                atom_lines.append(stripped.split())

    # Required columns
    needed = {"label_atom_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"}
    if not needed.issubset(col_map.keys()):
        raise ValueError(
            f"mmCIF missing required _atom_site columns: {needed - col_map.keys()}"
        )

    i_atom = col_map["label_atom_id"]
    i_seq = col_map["label_seq_id"]
    i_x = col_map["Cartn_x"]
    i_y = col_map["Cartn_y"]
    i_z = col_map["Cartn_z"]
    i_b = col_map["B_iso_or_equiv"]

    # Collect backbone atoms and all B-factors per residue
    residues: dict[int, dict[str, list[float]]] = {}
    bfactors: dict[int, list[float]] = {}

    for fields in atom_lines:
        if len(fields) <= max(i_atom, i_seq, i_x, i_y, i_z, i_b):
            continue
        atom_name = fields[i_atom].strip('"')
        try:
            res_seq = int(fields[i_seq])
        except ValueError:
            continue
        x = float(fields[i_x])
        y = float(fields[i_y])
        z = float(fields[i_z])
        b = float(fields[i_b])

        if res_seq not in bfactors:
            bfactors[res_seq] = []
        bfactors[res_seq].append(b)

        if atom_name not in _ATOM_NAMES:
            continue
        if res_seq not in residues:
            residues[res_seq] = {}
        residues[res_seq][atom_name] = [x, y, z]

    sorted_keys = sorted(residues.keys())
    coords = np.zeros((len(sorted_keys), 4, 3), dtype=np.float32)
    plddt = np.zeros(len(sorted_keys), dtype=np.float32)

    for i, rk in enumerate(sorted_keys):
        for j, aname in enumerate(_ATOM_NAMES):
            if aname in residues[rk]:
                coords[i, j] = residues[rk][aname]
        if rk in bfactors and bfactors[rk]:
            plddt[i] = sum(bfactors[rk]) / len(bfactors[rk])

    return coords, plddt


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
