"""AF3 structure prediction dataset for Cas9 distillation.

Scans AF3 output stages (``af3_stage*/af3_results.json``) and provides
lazy-loaded backbone coordinates + per-residue pLDDT from mmCIF files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from distilcas9.data.formats import read_mmcif_backbone
from distilcas9.utils.logging import get_logger

logger = get_logger("data.af3_dataset")


@dataclass
class AF3Record:
    """A single AF3 structure prediction entry."""

    id: str
    sequence: str
    length: int
    backbone_coords: np.ndarray  # (L, 4, 3)
    per_residue_plddt: np.ndarray  # (L,)
    ptm: float
    ranking_score: float
    cif_path: str


class AF3Dataset:
    """Dataset of AF3 Cas9 structure predictions.

    Expects a directory layout::

        data_dir/
          af3_stage_001/
            af3_results.json
            *.cif
          af3_stage_002/
            ...

    Each ``af3_results.json`` contains a list of prediction entries with
    fields: ``name``, ``sequence``, ``cif_file``, ``ptm``, ``ranking_score``,
    and optionally ``error``.  Entries with ``error != null`` are skipped.

    CIF files are lazy-loaded: only parsed on ``__getitem__`` access.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._index: list[dict] = []
        self._build_index()

    def _build_index(self) -> None:
        """Scan all af3_stage* directories and build a flat index."""
        stage_dirs = sorted(self.data_dir.glob("af3_stage*"))
        if not stage_dirs:
            logger.warning("No af3_stage* directories found in %s", self.data_dir)
            return

        for stage_dir in stage_dirs:
            results_file = stage_dir / "af3_results.json"
            if not results_file.exists():
                continue
            try:
                with open(results_file) as f:
                    entries = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Skipping %s: %s", results_file, e)
                continue

            if isinstance(entries, dict):
                entries = entries.get("predictions", [entries])

            for entry in entries:
                if entry.get("error") is not None:
                    continue
                cif_file = entry.get("cif_file", "")
                cif_path = stage_dir / cif_file
                if not cif_path.exists():
                    # Try finding any .cif file matching the name
                    name = entry.get("name", "")
                    candidates = list(stage_dir.glob(f"*{name}*.cif"))
                    if candidates:
                        cif_path = candidates[0]
                    else:
                        continue

                self._index.append({
                    "id": entry.get("name", cif_path.stem),
                    "sequence": entry.get("sequence", ""),
                    "ptm": float(entry.get("ptm", 0.0)),
                    "ranking_score": float(entry.get("ranking_score", 0.0)),
                    "cif_path": str(cif_path),
                })

        logger.info(
            "AF3Dataset: indexed %d valid entries from %d stages in %s",
            len(self._index), len(stage_dirs), self.data_dir,
        )

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> AF3Record:
        entry = self._index[idx]
        coords, plddt = read_mmcif_backbone(entry["cif_path"])
        return AF3Record(
            id=entry["id"],
            sequence=entry["sequence"],
            length=coords.shape[0],
            backbone_coords=coords,
            per_residue_plddt=plddt,
            ptm=entry["ptm"],
            ranking_score=entry["ranking_score"],
            cif_path=entry["cif_path"],
        )

    def get_entry_metadata(self, idx: int) -> dict:
        """Return index metadata without loading the CIF file."""
        return self._index[idx]
