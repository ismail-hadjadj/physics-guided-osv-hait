"""Structured canonical checkpoints with cryptographic locking."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from osv.utils.hashing import compute_file_sha256


REQUIRED_CANONICAL_METADATA = {
    "experiment_id", "epoch", "dataset", "fold", "seed", "git_commit", "config",
    "config_sha256", "train_writers", "validation_writers", "test_writers",
    "validation_metrics", "selection_criterion", "optimizer_state", "scheduler_state",
}


def save_canonical_checkpoint(
    model: nn.Module, optimizer: torch.optim.Optimizer, filepath: str,
    metadata: Dict[str, Any], scheduler: Optional[Any] = None,
) -> str:
    missing = sorted(REQUIRED_CANONICAL_METADATA - set(metadata))
    if missing:
        raise ValueError(f"Missing canonical checkpoint metadata: {missing}")
    payload = dict(metadata)
    payload["model_state_dict"] = model.state_dict()
    payload["optimizer_state"] = optimizer.state_dict()
    payload["scheduler_state"] = scheduler.state_dict() if scheduler is not None else None
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    torch.save(payload, filepath)
    sha256 = compute_file_sha256(filepath)
    with open(filepath + ".sha256", "w", encoding="utf-8") as handle:
        handle.write(sha256 + "\n")
    return sha256


def save_locked_checkpoint(model: nn.Module, filepath: str) -> str:
    """Legacy-compatible inference-only writer; canonical runs use save_canonical_checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    sha256 = compute_file_sha256(filepath)
    with open(filepath + ".sha256", "w", encoding="utf-8") as handle:
        handle.write(sha256 + "\n")
    return sha256


def load_checkpoint_payload(filepath: str, map_location: str = "cpu") -> Dict[str, Any]:
    if not os.path.exists(filepath):
        raise RuntimeError(f"ANTI-FABRICATION RULE: Checkpoint not found: {filepath}")
    payload = torch.load(filepath, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError("Checkpoint payload must be a dictionary")
    return payload


def validate_canonical_checkpoint(payload: Dict[str, Any]) -> None:
    missing = sorted((REQUIRED_CANONICAL_METADATA | {"model_state_dict"}) - set(payload))
    if missing:
        raise RuntimeError(f"Checkpoint is not canonical; missing keys: {missing}")


def load_model_checkpoint(model: nn.Module, filepath: str, map_location: str = "cpu",
                          require_canonical: bool = False):
    payload = load_checkpoint_payload(filepath, map_location)
    if "model_state_dict" in payload:
        if require_canonical:
            validate_canonical_checkpoint(payload)
        state_dict = payload["model_state_dict"]
    else:
        if require_canonical:
            raise RuntimeError("Legacy bare state dictionary is forbidden for canonical evaluation")
        state_dict = payload
    model.load_state_dict(state_dict)
    model.eval()
    return model
