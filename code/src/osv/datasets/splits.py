"""Canonical deterministic writer partitioning and fail-closed validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def validate_writer_split(split: Dict[str, Any], expected_counts: Optional[Dict[str, int]] = None) -> None:
    train = list(map(str, split.get("train_writers", split.get("train", []))))
    val = list(map(str, split.get("val_writers", split.get("validation", []))))
    test = list(map(str, split.get("test_writers", split.get("test", []))))
    if len(train) != len(set(train)) or len(val) != len(set(val)) or len(test) != len(set(test)):
        raise ValueError("Duplicate writer within a split partition")
    intersections = {
        "train_validation": set(train) & set(val),
        "train_test": set(train) & set(test),
        "validation_test": set(val) & set(test),
    }
    overlap = {key: sorted(value) for key, value in intersections.items() if value}
    if overlap:
        raise ValueError(f"Writer leakage detected: {overlap}")
    if expected_counts:
        actual = {"train": len(train), "validation": len(val), "test": len(test)}
        if actual != expected_counts:
            raise ValueError(f"Split counts {actual} do not match {expected_counts}")


def generate_cedar_5fold_splits(
    writers: Iterable[str], num_folds: int = 5, test_per_fold: int = 11,
    val_count: int = 8, seed: int = 42,
) -> List[Dict[str, Any]]:
    writers = sorted(set(map(str, writers)), key=lambda value: int(value))
    if len(writers) != 55 or num_folds != 5 or test_per_fold != 11 or val_count != 8:
        raise ValueError("Canonical CEDAR requires 55 writers, five folds, 11 test, and 8 validation")
    shuffled = np.asarray(writers, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    folds: List[Dict[str, Any]] = []
    for fold in range(num_folds):
        test = shuffled[fold * test_per_fold:(fold + 1) * test_per_fold].tolist()
        test_set = set(test)
        development = np.asarray([writer for writer in shuffled.tolist() if writer not in test_set], dtype=object)
        np.random.default_rng(seed + 13 * fold).shuffle(development)
        val = development[:val_count].tolist()
        train = development[val_count:].tolist()
        record = {
            "schema_version": "canonical-split-v1", "dataset": "CEDAR", "fold": fold,
            "seed": seed, "training_seed": seed + fold,
            "train_writers": train, "val_writers": val, "test_writers": test,
            "counts": {"train": 36, "validation": 8, "test": 11},
        }
        validate_writer_split(record, record["counts"])
        folds.append(record)
    all_test = [writer for fold in folds for writer in fold["test_writers"]]
    if len(all_test) != 55 or len(set(all_test)) != 55:
        raise ValueError("CEDAR outer folds do not cover each writer exactly once")
    return folds


def generate_sigcomp_splits(
    official_train_writers: Iterable[str], official_test_writers: Iterable[str],
    val_count: int = 2, seed: int = 42, dataset: str = "ICDAR2011",
) -> Dict[str, Any]:
    train_pool = sorted(set(map(str, official_train_writers)))
    test = sorted(set(map(str, official_test_writers)))
    if len(train_pool) != 10 or val_count != 2:
        raise ValueError("Canonical SigComp requires 10 official training writers and 2 validation writers")
    shuffled = np.asarray(train_pool, dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    record = {
        "schema_version": "canonical-split-v1", "dataset": dataset, "seed": seed,
        "training_seed": seed,
        "train_writers": shuffled[val_count:].tolist(),
        "val_writers": shuffled[:val_count].tolist(), "test_writers": test,
        "counts": {"train": 8, "validation": 2, "test": len(test)},
    }
    validate_writer_split(record, record["counts"])
    return record


def save_split(split: Dict[str, Any], path: str) -> None:
    validate_writer_split(split, split.get("counts"))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def load_split(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        split = json.load(handle)
    validate_writer_split(split, split.get("counts"))
    return split
