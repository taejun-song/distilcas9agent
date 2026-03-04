"""GPU memory optimization utilities for H200.

Provides mixed precision (bf16) context management, gradient
checkpointing setup, and memory monitoring for large protein models.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Generator, Optional

import torch
import torch.nn as nn

from distilcas9.utils.logging import get_logger

logger = get_logger("utils.gpu")


def setup_mixed_precision(
    enabled: bool = True,
    dtype: str = "bfloat16",
) -> torch.dtype:
    """Configure mixed precision training dtype.

    Args:
        enabled: whether to use mixed precision.
        dtype: precision type ('bfloat16' or 'float16').

    Returns:
        The torch dtype to use.
    """
    if not enabled:
        return torch.float32

    if dtype == "bfloat16" and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            logger.info("Mixed precision: bfloat16 enabled")
            return torch.bfloat16
        logger.warning("bfloat16 not supported, falling back to float16")
        return torch.float16

    if dtype == "float16":
        logger.info("Mixed precision: float16 enabled")
        return torch.float16

    return torch.float32


@contextmanager
def autocast_context(
    device_type: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    enabled: bool = True,
) -> Generator[None, None, None]:
    """Context manager for automatic mixed precision.

    Wraps torch.autocast for forward passes.
    """
    if enabled and torch.cuda.is_available():
        with torch.autocast(device_type=device_type, dtype=dtype):
            yield
    else:
        yield


def enable_gradient_checkpointing(
    model: nn.Module,
    checkpoint_segments: int = 4,
) -> None:
    """Enable gradient checkpointing on model trunk blocks.

    Reduces memory by recomputing activations during backward pass
    instead of storing them.  Trades ~30% speed for ~40% memory savings.

    Args:
        model: the model to modify (expects .trunk as ModuleList).
        checkpoint_segments: number of segments to checkpoint.
    """
    if not hasattr(model, "trunk"):
        logger.warning("Model has no .trunk attribute, skipping gradient checkpointing")
        return

    trunk = model.trunk
    if not isinstance(trunk, nn.ModuleList):
        logger.warning("model.trunk is not ModuleList, skipping")
        return

    n_layers = len(trunk)
    if n_layers == 0:
        return

    # Mark layers for checkpointing
    segment_size = max(1, n_layers // checkpoint_segments)
    checkpointed = 0

    for i, layer in enumerate(trunk):
        if i % segment_size == 0 and i > 0:
            # Use torch.utils.checkpoint on this layer's forward
            if hasattr(layer, "use_checkpoint"):
                layer.use_checkpoint = True
                checkpointed += 1

    logger.info(
        "Gradient checkpointing: %d/%d trunk layers checkpointed "
        "(segment_size=%d)",
        checkpointed, n_layers, segment_size,
    )


def log_gpu_memory(label: str = "") -> dict:
    """Log current GPU memory usage.

    Returns dict with memory stats in GB.
    """
    if not torch.cuda.is_available():
        return {"allocated_gb": 0, "reserved_gb": 0, "max_allocated_gb": 0}

    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9

    stats = {
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "max_allocated_gb": round(max_allocated, 2),
    }

    if label:
        logger.info(
            "GPU memory [%s]: %.2f GB allocated, %.2f GB reserved, %.2f GB peak",
            label, allocated, reserved, max_allocated,
        )

    return stats


def estimate_batch_size(
    model: nn.Module,
    seq_len: int = 1300,
    gpu_memory_gb: float = 141.0,
    safety_factor: float = 0.7,
) -> int:
    """Estimate maximum batch size for H200 GPU.

    Rough estimation based on model parameters and sequence length.
    The safety factor reserves memory for activations, optimizer states,
    and system overhead.

    Args:
        model: the model to estimate for.
        seq_len: sequence length.
        gpu_memory_gb: total GPU memory in GB.
        safety_factor: fraction of memory to use.

    Returns:
        Estimated maximum batch size.
    """
    param_count = sum(p.numel() for p in model.parameters())
    param_memory_gb = param_count * 4 / 1e9  # float32

    # Activation memory estimate: ~4 * params * seq_len / 1024
    activation_per_sample_gb = param_count * seq_len * 4 / (1024 * 1e9)

    available = gpu_memory_gb * safety_factor
    # Reserve for model params + optimizer states (2x for Adam)
    available -= param_memory_gb * 3

    if available <= 0:
        return 1

    batch_size = int(available / max(activation_per_sample_gb, 1e-6))
    batch_size = max(1, min(batch_size, 512))

    logger.info(
        "Estimated batch size: %d (params=%.1fM, seq_len=%d, "
        "gpu=%.0fGB, safety=%.0f%%)",
        batch_size, param_count / 1e6, seq_len,
        gpu_memory_gb, safety_factor * 100,
    )
    return batch_size


def find_resume_checkpoint(
    checkpoint_dir: str,
    pattern: str = "policy_iter_*.pt",
) -> Optional[str]:
    """Find the latest checkpoint in a directory for resume.

    Args:
        checkpoint_dir: directory containing checkpoints.
        pattern: glob pattern for checkpoint files.

    Returns:
        Path to the latest checkpoint, or None.
    """
    from pathlib import Path
    import glob

    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None

    checkpoints = sorted(glob.glob(str(ckpt_dir / pattern)))
    if not checkpoints:
        # Try other common patterns
        for alt_pattern in ["student_*.pt", "checkpoint_*.pt", "*.pt"]:
            checkpoints = sorted(glob.glob(str(ckpt_dir / alt_pattern)))
            if checkpoints:
                break

    if checkpoints:
        latest = checkpoints[-1]
        logger.info("Found resume checkpoint: %s", latest)
        return latest

    return None
