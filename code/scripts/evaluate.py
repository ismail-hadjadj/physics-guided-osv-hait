#!/usr/bin/env python3
"""Strict checkpoint-to-raw-score canonical evaluation CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from osv.config import load_canonical_config, smoke_config
from osv.datasets.pairs import SignaturePairRecord
from osv.evaluation.evaluator import evaluate_biometric_metrics, save_raw_scores
from osv.models.siamese_vit import SiameseViT, TinySmokeSiamese
from osv.training.checkpointing import load_checkpoint_payload, load_model_checkpoint, validate_canonical_checkpoint
from osv.training.pipeline import infer_records


def _read_pairs(path: str):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(SignaturePairRecord(**json.loads(line)))
    if not records:
        raise RuntimeError("Evaluation pair list is empty")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a canonical OSV checkpoint on a held-out pair list")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pairs-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke-model", action="store_true")
    args = parser.parse_args()
    cfg = load_canonical_config(args.config)
    if args.smoke_model:
        cfg = smoke_config(cfg)
    payload = load_checkpoint_payload(args.checkpoint)
    validate_canonical_checkpoint(payload)
    records = _read_pairs(args.pairs_jsonl)
    allowed_test_writers = set(map(str, payload["test_writers"]))
    allowed_test_writers.update(writer.split(":", 1)[1] for writer in list(allowed_test_writers)
                                if ":" in writer)
    observed = {record.writer_id for record in records}
    if not observed.issubset(allowed_test_writers):
        raise RuntimeError("Evaluation pair list contains writers outside the checkpoint's held-out test split")
    if args.smoke_model:
        model = TinySmokeSiamese(int(cfg["model"]["embedding_dim"]), float(cfg["model"]["dropout"]))
    else:
        # Evaluation does not need to fetch pretrained weights: the complete selected state is mandatory.
        model = SiameseViT(cfg["model"]["backbone"], pretrained=False,
                           embedding_dim=int(cfg["model"]["embedding_dim"]),
                           freeze_blocks=int(cfg["model"]["freeze_depth"]),
                           use_l2_norm=bool(cfg["model"]["l2_normalization"]),
                           dropout=float(cfg["model"]["dropout"]))
    load_model_checkpoint(model, args.checkpoint, require_canonical=True)
    raw = infer_records(model, records, cfg, __import__("torch").device("cpu"))
    output = Path(args.output_dir)
    raw_path = output / "raw_scores.npz"
    save_raw_scores(str(raw_path), raw["distance"], raw["label"], raw["pair_type"],
                    raw["pair_id"], raw["writer_id"])
    metrics = evaluate_biometric_metrics(raw["label"], raw["distance"], raw["pair_type"],
                                         int(cfg["evaluation"]["num_thresholds"]),
                                         float(cfg["evaluation"]["threshold_padding"]))
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"raw_scores": str(raw_path), "metrics": str(output / "metrics.json")}, indent=2))


if __name__ == "__main__":
    main()
