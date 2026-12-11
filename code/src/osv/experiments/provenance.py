"""Canonical run provenance and immutable manifest helpers."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from osv.utils.environment import capture_environment_specifications, get_git_executable
from osv.utils.hashing import compute_dict_sha256, compute_file_sha256


def get_local_git_commit(repo_path: str = ".") -> str:
    try:
        result = subprocess.run([get_git_executable(), "rev-parse", "HEAD"], cwd=repo_path,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except Exception:
        return "LOCAL_UNCOMMITTED"


def get_git_status(repo_path: str = ".") -> str:
    result = subprocess.run([get_git_executable(), "status", "--porcelain"], cwd=repo_path,
                            capture_output=True, text=True, check=True)
    return result.stdout


def assert_clean_git(repo_path: str = ".") -> None:
    status = get_git_status(repo_path)
    if status.strip():
        raise RuntimeError("Canonical benchmark execution requires a clean Git worktree")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_provenance_record(
    experiment_id: str, dataset: str, fold: Any, seed: int, config: Dict[str, Any],
    train_writers: List[str], val_writers: List[str], test_writers: List[str],
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    record = {
        "experiment_id": experiment_id, "local_git_commit": get_local_git_commit(),
        "dataset": dataset, "fold": fold, "seed": seed,
        "config_sha256": compute_dict_sha256(config), "train_writers": train_writers,
        "val_writers": val_writers, "test_writers": test_writers,
        "environment": capture_environment_specifications(),
    }
    if checkpoint_path and os.path.exists(checkpoint_path):
        record["checkpoint_sha256"] = compute_file_sha256(checkpoint_path)
    return record


def build_run_manifest(
    experiment_id: str, dataset: str, fold: Any, seed: int, config_path: str,
    split_path: str, checkpoint_path: str, start_time: str, end_time: str,
    command_line: Optional[List[str]] = None, repo_path: str = ".",
) -> Dict[str, Any]:
    for path in (config_path, split_path, checkpoint_path):
        if not os.path.exists(path):
            raise RuntimeError(f"Provenance input does not exist: {path}")
    return {
        "schema_version": "canonical-run-manifest-v1",
        "experiment_id": experiment_id,
        "dataset": dataset,
        "fold": fold,
        "seed": int(seed),
        "git_commit": get_local_git_commit(repo_path),
        "config_path": str(Path(config_path).resolve()),
        "config_sha256": compute_file_sha256(config_path),
        "split_file": str(Path(split_path).resolve()),
        "split_sha256": compute_file_sha256(split_path),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "software_versions_and_hardware": capture_environment_specifications(),
        "command_line": shlex.join(command_line or sys.argv),
        "start_time": start_time,
        "end_time": end_time,
    }


def write_manifest(record: Dict[str, Any], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite immutable provenance manifest: {target}")
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
