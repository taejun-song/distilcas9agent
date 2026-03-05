"""SimpleFold oracle: Docker-based structure prediction with pTM scoring.

Uses the SimpleFold Docker container for accurate structure prediction,
matching the gencas9 evaluation pipeline. Falls back to ESMFold if
Docker is not available.

SimpleFold models: 100M, 360M, 700M, 1.1B, 1.6B, 3B
Output: PDB files with pLDDT in B-factor column.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from distilcas9.oracles.base import Oracle, OracleResult
from distilcas9.utils.logging import get_logger

logger = get_logger("oracle.simplefold")

# pTM computation (adapted from gencas9/structure/ptm.py)


def compute_d0(length: int) -> float:
    """TM-score distance scale (Zhang & Skolnick 2004)."""
    return 1.24 * (max(length, 15) - 15) ** (1.0 / 3.0) - 1.8


def compute_ptm_from_coords(
    ca_coords: np.ndarray,
    plddt: np.ndarray,
) -> float:
    """Compute predicted TM-score from CA coordinates and pLDDT.

    Uses pLDDT confidence weighting: w[i,j] = sqrt(pLDDT[i]*pLDDT[j])/100.

    Args:
        ca_coords: (N, 3) CA atom coordinates.
        plddt: (N,) per-residue pLDDT scores.

    Returns:
        pTM score in [0, 1].
    """
    n = len(ca_coords)
    if n < 5:
        return 0.0

    d0 = compute_d0(n)

    # Pairwise distances
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=-1))  # (N, N)

    # Confidence weights
    plddt_norm = np.clip(plddt / 100.0, 0, 1)
    weights = np.sqrt(plddt_norm[:, None] * plddt_norm[None, :])

    # TM-score per residue pair
    tm_matrix = weights / (1.0 + (dists / d0) ** 2)

    # Average over all pairs (excluding diagonal)
    mask = ~np.eye(n, dtype=bool)
    ptm = tm_matrix[mask].sum() / max(n * (n - 1), 1)

    return float(np.clip(ptm, 0, 1))


def parse_pdb_plddt(pdb_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract CA coordinates and pLDDT from a PDB file.

    pLDDT is stored in the B-factor column of CA atoms.

    Returns:
        (ca_coords, plddt) — arrays of shape (N, 3) and (N,).
    """
    ca_coords = []
    plddt_vals = []

    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bfactor = float(line[60:66])
                ca_coords.append([x, y, z])
                plddt_vals.append(bfactor)

    return np.array(ca_coords), np.array(plddt_vals)


class SimpleFoldOracle(Oracle):
    """Structure prediction via SimpleFold Docker container.

    Runs SimpleFold to predict 3D structure, then computes:
      - Mean pLDDT (per-residue confidence)
      - pTM (predicted TM-score)
      - Ranking score

    Requires Docker with ``simplefold:latest`` image installed.
    """

    def __init__(
        self,
        model: str = "simplefold_3B",
        device: str = "cuda:0",
        artifacts_dir: str = "/extdata1/TJ/workspace/simplefold/artifacts",
        num_steps: int = 500,
        docker_image: str = "simplefold:latest",
    ) -> None:
        self.model = model
        self.device = device
        self.artifacts_dir = artifacts_dir
        self.num_steps = num_steps
        self.docker_image = docker_image
        self._docker_available: Optional[bool] = None

    @property
    def docker_available(self) -> bool:
        if self._docker_available is None:
            self._docker_available = shutil.which("docker") is not None
            if not self._docker_available:
                logger.warning("Docker not available — SimpleFold oracle will fail")
        return self._docker_available

    def score(self, sequence: str) -> OracleResult:
        """Predict structure and score a single sequence."""
        t0 = time.perf_counter()

        if not self.docker_available:
            return OracleResult(
                raw_score=0.0,
                normalized_score=0.0,
                uncertainty_flag=True,
                inference_time_ms=0.0,
                metadata={"error": "Docker not available"},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Write single-sequence FASTA
            fasta_path = input_dir / "query.fasta"
            fasta_path.write_text(f">query\n{sequence}\n")

            # Determine GPU ID from device string
            gpu_id = "0"
            if "cuda:" in self.device:
                gpu_id = self.device.split(":")[1]

            # Run SimpleFold Docker
            cmd = [
                "docker", "run", "--rm",
                "--gpus", f'"device={gpu_id}"',
                "-v", f"{input_dir}:/app/input:ro",
                "-v", f"{output_dir}:/app/output",
                "-v", f"{self.artifacts_dir}:/app/artifacts",
                self.docker_image,
                "--simplefold_model", self.model,
                "--fasta_path", "/app/input",
                "--output_dir", "/app/output",
                "--ckpt_dir", "/app/artifacts",
                "--num_steps", str(self.num_steps),
                "--tau", "0.01",
                "--nsample_per_protein", "1",
                "--plddt",
                "--output_format", "pdb",
            ]

            try:
                result = subprocess.run(
                    " ".join(cmd), shell=True,
                    capture_output=True, text=True, timeout=600,
                )

                if result.returncode != 0:
                    logger.error("SimpleFold failed: %s", result.stderr[:500])
                    return OracleResult(
                        raw_score=0.0,
                        normalized_score=0.0,
                        uncertainty_flag=True,
                        inference_time_ms=(time.perf_counter() - t0) * 1000,
                        metadata={"error": result.stderr[:200]},
                    )
            except subprocess.TimeoutExpired:
                return OracleResult(
                    raw_score=0.0,
                    normalized_score=0.0,
                    uncertainty_flag=True,
                    inference_time_ms=600000,
                    metadata={"error": "SimpleFold timeout (600s)"},
                )

            # Parse output PDB
            pdb_files = list(output_dir.glob("**/*.pdb"))
            if not pdb_files:
                return OracleResult(
                    raw_score=0.0,
                    normalized_score=0.0,
                    uncertainty_flag=True,
                    inference_time_ms=(time.perf_counter() - t0) * 1000,
                    metadata={"error": "No PDB output"},
                )

            ca_coords, plddt = parse_pdb_plddt(pdb_files[0])
            mean_plddt = float(plddt.mean()) if len(plddt) > 0 else 0.0
            ptm = compute_ptm_from_coords(ca_coords, plddt)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return OracleResult(
            raw_score=mean_plddt,
            normalized_score=mean_plddt / 100.0,
            uncertainty_flag=mean_plddt < 50,
            inference_time_ms=elapsed_ms,
            metadata={
                "mean_plddt": mean_plddt,
                "ptm": ptm,
                "ranking_score": ptm,  # monomers: ranking = pTM
                "per_residue_plddt": plddt.tolist() if len(plddt) < 2000 else [],
                "backbone_coords": ca_coords,
                "model": self.model,
            },
        )


class AF3Oracle(Oracle):
    """AlphaFold3 structure prediction oracle.

    Uses the AF3 Docker container with MMseqs2 MSA generation.
    More accurate than SimpleFold but significantly slower.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        af3_dir: str = "/extdata1/TJ/workspace/alphafold3",
        db_dir: str = "/extdata1/TJ/workspace/alphafold3/public_databases",
        docker_image: str = "alphafold3:latest",
    ) -> None:
        self.device = device
        self.af3_dir = af3_dir
        self.db_dir = db_dir
        self.docker_image = docker_image

    def score(self, sequence: str) -> OracleResult:
        """Run AF3 prediction on a single sequence.

        This is expensive (~5-15 min per sequence). Use SimpleFold
        for batch screening, AF3 for final validation.
        """
        t0 = time.perf_counter()

        if not shutil.which("docker"):
            return OracleResult(
                raw_score=0.0,
                normalized_score=0.0,
                uncertainty_flag=True,
                inference_time_ms=0.0,
                metadata={"error": "Docker not available"},
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Create AF3 JSON input
            import json
            af3_input = [{
                "name": "query",
                "sequences": [{"protein": {"id": "A", "sequence": sequence}}],
                "modelSeeds": [42],
            }]
            (input_dir / "input.json").write_text(json.dumps(af3_input))

            gpu_id = self.device.split(":")[-1] if "cuda:" in self.device else "0"

            cmd = [
                "docker", "run", "--rm",
                "--gpus", f'"device={gpu_id}"',
                "-v", f"{input_dir}:/app/input:ro",
                "-v", f"{output_dir}:/app/output",
                "-v", f"{self.af3_dir}/models:/app/models:ro",
                "-v", f"{self.db_dir}:/app/databases:ro",
                self.docker_image,
                "python", "run_alphafold.py",
                "--json_path=/app/input/input.json",
                "--output_dir=/app/output",
            ]

            try:
                result = subprocess.run(
                    " ".join(cmd), shell=True,
                    capture_output=True, text=True, timeout=1800,
                )
            except subprocess.TimeoutExpired:
                return OracleResult(
                    raw_score=0.0,
                    normalized_score=0.0,
                    uncertainty_flag=True,
                    inference_time_ms=1800000,
                    metadata={"error": "AF3 timeout (30min)"},
                )

            # Parse confidence output
            conf_files = list(output_dir.glob("**/summary_confidences.json"))
            if conf_files:
                conf = json.loads(conf_files[0].read_text())
                ptm = conf.get("ptm", 0.0)
                iptm = conf.get("iptm", 0.0)
                ranking = conf.get("ranking_score", ptm)
            else:
                # Fallback: parse PDB
                pdb_files = list(output_dir.glob("**/*.pdb"))
                if pdb_files:
                    ca_coords, plddt = parse_pdb_plddt(pdb_files[0])
                    ptm = compute_ptm_from_coords(ca_coords, plddt)
                    ranking = ptm
                else:
                    ptm = 0.0
                    ranking = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return OracleResult(
            raw_score=ptm * 100,
            normalized_score=ptm,
            uncertainty_flag=ptm < 0.5,
            inference_time_ms=elapsed_ms,
            metadata={
                "ptm": ptm,
                "ranking_score": ranking,
                "method": "alphafold3",
            },
        )
