"""Agentic self-correction controller (FR-011).

Rule-based state machine that classifies failure modes and modifies
generation prompts to recover.

Failure modes and actions:
- structural_failure (pLDDT < 80 majority) → reduce target length
- undesignable (ProteinMPNN fails) → new noise seed
- no_functional (cleavage below baseline) → increase PAM conditioning
- novelty_collapse (Hamming < 200) → increase temperature
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from distilcas9.utils.logging import get_logger

logger = get_logger("rl.agentic_controller")


class FailureMode(Enum):
    NONE = auto()
    STRUCTURAL_FAILURE = auto()
    UNDESIGNABLE = auto()
    NO_FUNCTIONAL = auto()
    NOVELTY_COLLAPSE = auto()


@dataclass
class PromptModification:
    """Describes a modification to generation parameters."""

    failure_mode: FailureMode
    action: str
    parameter: str
    old_value: float | str
    new_value: float | str


class AgenticController:
    """Rule-based state machine for agentic self-correction.

    Classifies episode metrics into failure modes and prescribes
    prompt modifications with configurable max retries.
    """

    def __init__(
        self,
        max_retries: int = 3,
        plddt_threshold: float = 80.0,
        hamming_threshold: float = 200.0,
        functional_threshold: float = 0.3,
        designability_threshold: float = 0.3,
    ) -> None:
        self.max_retries = max_retries
        self.plddt_threshold = plddt_threshold
        self.hamming_threshold = hamming_threshold
        self.functional_threshold = functional_threshold
        self.designability_threshold = designability_threshold
        self._retry_count: int = 0
        self._modifications: list[PromptModification] = []

    def classify_failure(self, metrics: dict) -> FailureMode:
        """Classify the dominant failure mode from episode metrics."""
        plddt_pass_rate = metrics.get("plddt_pass_rate", 1.0)
        mean_designability = metrics.get("mean_designability", 1.0)
        mean_functional = metrics.get("mean_functional", 1.0)
        mean_hamming = metrics.get("mean_hamming", 999)

        if plddt_pass_rate < 0.5:
            return FailureMode.STRUCTURAL_FAILURE
        if mean_designability < self.designability_threshold:
            return FailureMode.UNDESIGNABLE
        if mean_functional < self.functional_threshold:
            return FailureMode.NO_FUNCTIONAL
        if mean_hamming < self.hamming_threshold:
            return FailureMode.NOVELTY_COLLAPSE
        return FailureMode.NONE

    def prescribe(
        self,
        failure: FailureMode,
        current_params: dict,
    ) -> PromptModification | None:
        """Prescribe a prompt modification for the given failure mode."""
        if failure == FailureMode.NONE:
            self._retry_count = 0
            return None

        if self._retry_count >= self.max_retries:
            logger.warning(
                "Max retries (%d) reached for %s, proceeding without correction",
                self.max_retries,
                failure.name,
            )
            self._retry_count = 0
            return None

        self._retry_count += 1

        if failure == FailureMode.STRUCTURAL_FAILURE:
            old_len = current_params.get("target_length", 1300)
            new_len = max(400, int(old_len * 0.9))
            mod = PromptModification(
                failure_mode=failure,
                action="reduce_length",
                parameter="target_length",
                old_value=old_len,
                new_value=new_len,
            )
        elif failure == FailureMode.UNDESIGNABLE:
            old_seed = current_params.get("noise_seed", 42)
            mod = PromptModification(
                failure_mode=failure,
                action="new_noise_seed",
                parameter="noise_seed",
                old_value=old_seed,
                new_value=old_seed + self._retry_count * 1000,
            )
        elif failure == FailureMode.NO_FUNCTIONAL:
            old_pam = current_params.get("pam_conditioning", 0.5)
            mod = PromptModification(
                failure_mode=failure,
                action="increase_pam_conditioning",
                parameter="pam_conditioning",
                old_value=old_pam,
                new_value=min(1.0, old_pam + 0.2),
            )
        elif failure == FailureMode.NOVELTY_COLLAPSE:
            old_temp = current_params.get("temperature", 0.8)
            mod = PromptModification(
                failure_mode=failure,
                action="increase_temperature",
                parameter="temperature",
                old_value=old_temp,
                new_value=min(2.0, old_temp + 0.3),
            )
        else:
            return None

        self._modifications.append(mod)
        logger.info(
            "Agentic correction (retry %d/%d): %s — %s: %s → %s",
            self._retry_count,
            self.max_retries,
            failure.name,
            mod.action,
            mod.old_value,
            mod.new_value,
        )
        return mod

    def __call__(self, metrics: dict) -> dict:
        """Classify failure and prescribe correction.

        Returns dict with retry info and any modifications.
        """
        failure = self.classify_failure(metrics)
        current_params = {
            "target_length": metrics.get("target_length", 1300),
            "temperature": metrics.get("temperature", 0.8),
            "noise_seed": metrics.get("noise_seed", 42),
            "pam_conditioning": metrics.get("pam_conditioning", 0.5),
        }
        mod = self.prescribe(failure, current_params)
        return {
            "failure_mode": failure.name,
            "retries": self._retry_count,
            "modification": mod,
        }

    @property
    def modifications(self) -> list[PromptModification]:
        return list(self._modifications)
