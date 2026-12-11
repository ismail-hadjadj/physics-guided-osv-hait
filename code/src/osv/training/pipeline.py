"""End-to-end canonical OSV training, selection, evaluation, and provenance pipeline."""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from osv.config import apply_config_overrides, load_canonical_config, smoke_config
from osv.datasets.pairs import (BalancedBatchSampler, PairDataset, SignaturePairRecord,
                                build_pair_records, indices_for_balance)
from osv.datasets.splits import load_split, validate_writer_split
from osv.evaluation.evaluator import evaluate_biometric_metrics, save_raw_scores
from osv.experiments.provenance import (assert_clean_git, build_run_manifest, get_git_status,
                                        get_local_git_commit, utc_now, write_manifest)
from osv.utils.environment import capture_environment_specifications
from osv.losses.adaptive_contrastive import AdaptiveContrastiveLoss
from osv.models.siamese_vit import build_model_from_config
from osv.synthesis.hard_negative_generator import HardNegativeGenerator
from osv.training.checkpointing import (load_model_checkpoint, save_canonical_checkpoint)
from osv.training.curriculum import CurriculumScheduler
from osv.utils.hashing import compute_file_sha256
from osv.utils.seed import seed_everything


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _jsonl_dump(path: Path, records: Sequence[SignaturePairRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")


def _mapping_jsonl_dump(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), sort_keys=True) + "\n")


def _dataset_inventory(repo: Path, corpora: Sequence[Tuple[str, Mapping[str, Mapping[str, Sequence[str]]]]]) -> Dict[str, Any]:
    records = []
    seen = set()
    for dataset_name, corpus in corpora:
        for kind in ("genuine", "skilled"):
            for writer, paths in sorted(corpus[kind].items()):
                for raw_path in sorted(paths):
                    path = Path(raw_path).resolve()
                    key = (dataset_name, str(path))
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        display_path = str(path.relative_to(repo))
                    except ValueError:
                        display_path = str(path)
                    records.append({"dataset": dataset_name, "writer_id": str(writer), "kind": kind,
                                    "path": display_path, "bytes": path.stat().st_size,
                                    "sha256": compute_file_sha256(str(path))})
    return {"schema_version": "canonical-dataset-inventory-v1", "samples": records,
            "sample_count": len(records)}


def _restrict_corpus(corpus: Mapping[str, Mapping[str, Sequence[str]]],
                     writers: Sequence[str]) -> Dict[str, Dict[str, List[str]]]:
    allowed = set(map(str, writers))
    return {kind: {writer: list(paths) for writer, paths in corpus[kind].items() if writer in allowed}
            for kind in ("genuine", "skilled")}


def _write_and_verify_hash_manifest(run_dir: Path) -> Path:
    excluded = {"hash_manifest.sha256", "run_status.json"}
    entries = []
    for path in sorted(item for item in run_dir.rglob("*") if item.is_file() and item.name not in excluded):
        entries.append((compute_file_sha256(str(path)), path.relative_to(run_dir).as_posix()))
    manifest_path = run_dir / "hash_manifest.sha256"
    manifest_path.write_text("".join(f"{digest}  {relative}\n" for digest, relative in entries),
                             encoding="utf-8")
    for expected, relative in entries:
        if compute_file_sha256(str(run_dir / relative)) != expected:
            raise RuntimeError(f"Hash manifest verification failed: {relative}")
    return manifest_path


def _write_fixture_image(path: Path, writer_index: int, sample_index: int, skilled: bool) -> None:
    image = np.full((48, 96), 255, dtype=np.uint8)
    offset = 2 * writer_index + (3 if skilled else 0)
    points = np.asarray([
        [5, 28 + offset], [20, 15 + sample_index], [38, 30 + offset],
        [58, 13 + writer_index], [88, 27 + sample_index + (2 if skilled else 0)],
    ], dtype=np.int32)
    cv2.polylines(image, [points], False, 0, 1)
    if skilled:
        cv2.line(image, (30, 34), (66, 34 + writer_index), 0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to write smoke fixture: {path}")


def create_smoke_fixture(root: Path, config: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, List[str]]]]:
    counts = config["smoke"]["writer_counts"]
    total_writers = int(counts["train"]) + int(counts["validation"]) + int(counts["test"])
    writers = [f"S{index:02d}" for index in range(1, total_writers + 1)]
    train_end = int(counts["train"])
    val_end = train_end + int(counts["validation"])
    split = {
        "schema_version": "canonical-smoke-split-v1", "dataset": config["experiment"]["dataset"],
        "fold": "smoke", "seed": int(config["training"]["seed"]),
        "train_writers": writers[:train_end], "val_writers": writers[train_end:val_end],
        "test_writers": writers[val_end:],
        "counts": {"train": train_end, "validation": val_end - train_end,
                   "test": total_writers - val_end},
    }
    validate_writer_split(split, split["counts"])
    genuine: Dict[str, List[str]] = defaultdict(list)
    skilled: Dict[str, List[str]] = defaultdict(list)
    for writer_index, writer in enumerate(writers):
        for sample_index in range(int(config["smoke"]["images_per_writer"])):
            genuine_path = root / "genuine" / writer / f"genuine_{sample_index:02d}.png"
            skilled_path = root / "skilled" / writer / f"skilled_{sample_index:02d}.png"
            _write_fixture_image(genuine_path, writer_index, sample_index, False)
            _write_fixture_image(skilled_path, writer_index, sample_index, True)
            genuine[writer].append(str(genuine_path))
            skilled[writer].append(str(skilled_path))
    return split, {"genuine": dict(genuine), "skilled": dict(skilled)}


def load_corpus(config: Mapping[str, Any], repo_root: Path,
                data_profile: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, List[str]]]:
    data = dict(data_profile or config["data"])
    root = repo_root / data["root"]
    if not root.exists():
        raise RuntimeError(f"Canonical dataset root is missing: {root}")
    genuine: Dict[str, List[str]] = defaultdict(list)
    skilled: Dict[str, List[str]] = defaultdict(list)
    parser = data["writer_parser"]
    if parser == "cedar_filename":
        for path in sorted(root.glob(data["genuine_glob"])):
            parts = path.stem.split("_")
            if len(parts) < 2:
                raise RuntimeError(f"Cannot parse CEDAR writer from {path}")
            genuine[parts[1]].append(str(path))
        for path in sorted(root.glob(data["skilled_glob"])):
            parts = path.stem.split("_")
            if len(parts) < 2:
                raise RuntimeError(f"Cannot parse CEDAR writer from {path}")
            skilled[parts[1]].append(str(path))
    elif parser == "sigcomp_manifest":
        inventory_path = root / data["inventory_file"]
        if not inventory_path.exists():
            raise RuntimeError(f"Explicit SigComp canonical inventory is required: {inventory_path}")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        for record in inventory["samples"]:
            path = root / record["path"]
            target = genuine if record["kind"] == "genuine" else skilled
            target[str(record["writer_id"])].append(str(path))
    else:
        raise ValueError(f"Unknown writer_parser: {parser}")
    if not genuine or not skilled:
        raise RuntimeError("Canonical corpus indexing produced no genuine or skilled signatures")
    return {"genuine": dict(genuine), "skilled": dict(skilled)}


def generate_selected_synthetics(
    corpus: Mapping[str, Mapping[str, Sequence[str]]], train_writers: Sequence[str],
    config: Mapping[str, Any], output_dir: Path,
) -> Dict[str, List[str]]:
    generator = HardNegativeGenerator(dict(config))
    selected_by_writer: Dict[str, List[str]] = defaultdict(list)
    manifest = []
    output_dir.mkdir(parents=True, exist_ok=True)
    base_seed = int(config["training"]["seed"])
    for writer_index, writer in enumerate(train_writers):
        for image_index, source_path in enumerate(sorted(corpus["genuine"].get(writer, []))):
            source = cv2.imread(source_path, cv2.IMREAD_GRAYSCALE)
            if source is None:
                raise FileNotFoundError(source_path)
            candidate_seed = base_seed + writer_index * 10000 + image_index * 1000
            candidates = generator.generate_candidates_for_image(source, base_seed=candidate_seed)
            for candidate in candidates:
                filename = f"{writer}_{image_index:03d}_cand{candidate['candidate_index']}_rank{candidate['rank']}.png"
                path = output_dir / filename
                # Generator canvas uses white ink on black; canonical image files use black ink on white.
                if not cv2.imwrite(str(path), 255 - candidate["image"]):
                    raise RuntimeError(f"Failed to save synthetic candidate: {path}")
                entry = {key: value for key, value in candidate.items() if key != "image"}
                entry.update({"manifest_id": path.stem, "writer_id": writer,
                              "source_path": source_path,
                              "source_sha256": compute_file_sha256(source_path),
                              "generated_path": str(path),
                              "generated_sha256": compute_file_sha256(str(path))})
                manifest.append(entry)
                if candidate["selected"]:
                    selected_by_writer[writer].append(str(path))
    _mapping_jsonl_dump(output_dir / "all_candidates.jsonl", manifest)
    _mapping_jsonl_dump(output_dir / "selected.jsonl",
                        [entry for entry in manifest if bool(entry["selected"])])
    if any(writer not in selected_by_writer for writer in train_writers):
        raise RuntimeError("Every training writer must contribute selected synthetic negatives")
    return dict(selected_by_writer)


def _loss_from_config(config: Mapping[str, Any]) -> AdaptiveContrastiveLoss:
    loss = config["loss"]
    if loss["name"] != "adaptive_contrastive":
        raise ValueError("Unknown canonical loss")
    return AdaptiveContrastiveLoss(
        m_min=float(loss["m_min"]), m_max=float(loss["m_max"]), k=float(loss["k"]),
        t0=float(loss["t0"]), fixed_margin=(None if loss["margin_schedule"] == "sigmoidal"
                                             else float(loss["fixed_margin"])),
        label_smoothing=float(loss["label_smoothing"]),
        synthetic_weight=float(loss["synthetic_weight"]),
    )


def _optimizer_from_config(model: torch.nn.Module, config: Mapping[str, Any]):
    training = config["training"]
    if training["optimizer"] != "AdamW":
        raise ValueError("Canonical optimizer must be AdamW")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]),
                                  weight_decay=float(training["weight_decay"]))
    scheduler = None
    if training["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(training["epochs"]), eta_min=float(training["eta_min"]))
    elif training["scheduler"] != "none":
        raise ValueError("Unsupported scheduler")
    return optimizer, scheduler


def checkpoint_is_better(candidate: Mapping[str, float], best: Optional[Mapping[str, float]],
                         selection: Mapping[str, Any]) -> bool:
    if best is None:
        return True
    tolerance = float(selection["tolerance"])
    ordered = [selection["primary_metric"], selection["secondary_metric"], selection["tertiary_metric"]]
    for field in ordered:
        difference = float(candidate[field]) - float(best[field])
        if abs(difference) > tolerance:
            return difference < 0.0
    return int(candidate["epoch"]) < int(best["epoch"])


def infer_records(model: torch.nn.Module, records: Sequence[SignaturePairRecord],
                  config: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    dataset = PairDataset(records, config["preprocessing"], config["loss"]["synthetic_weight"])
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False,
                        num_workers=int(config["training"]["num_workers"]))
    distances: List[float] = []
    labels: List[float] = []
    pair_types: List[str] = []
    pair_ids: List[str] = []
    writer_ids: List[str] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            z1, z2 = model(batch["image1"].to(device), batch["image2"].to(device))
            distance = model.compute_distance(z1, z2).cpu().numpy()
            distances.extend(map(float, distance))
            labels.extend(map(float, batch["label"].numpy()))
            pair_types.extend(map(str, batch["pair_type"]))
            pair_ids.extend(map(str, batch["pair_id"]))
            writer_ids.extend(map(str, batch["writer_id"]))
    return {"distance": np.asarray(distances), "label": np.asarray(labels),
            "pair_type": pair_types, "pair_id": pair_ids, "writer_id": writer_ids}


class CanonicalTrainer:
    """Trainer intentionally accepts no test records, preventing test use during fitting."""
    def __init__(self, model: torch.nn.Module, config: Mapping[str, Any], split: Mapping[str, Any],
                 run_dir: Path, device: torch.device):
        self.model, self.config, self.split = model, config, split
        self.run_dir, self.device = run_dir, device
        self.loss_fn = _loss_from_config(config)
        self.optimizer, self.scheduler = _optimizer_from_config(model, config)
        available_negatives = ["random", "skilled"]
        if bool(config["synthesis"]["enabled"]):
            available_negatives.append("synthetic")
        curriculum_config = {
            key: {"epochs": list(value["epochs"]),
                  "negatives": (list(value["negatives"]) if config["training"]["curriculum_enabled"]
                                else list(available_negatives))}
            for key, value in config["curriculum"].items()
        }
        if not bool(config["synthesis"]["enabled"]):
            for stage in curriculum_config.values():
                stage["negatives"] = [name for name in stage["negatives"] if name != "synthetic"]
        self.curriculum = CurriculumScheduler(curriculum_config)
        self.history: List[Dict[str, Any]] = []

    def fit(self, training_records: Sequence[SignaturePairRecord],
            validation_records: Sequence[SignaturePairRecord]) -> Tuple[Path, Dict[str, Any]]:
        self.model.to(self.device)
        best: Optional[Dict[str, Any]] = None
        best_path: Optional[Path] = None
        training = self.config["training"]
        for epoch in range(1, int(training["epochs"]) + 1):
            active = self.curriculum.filter_records(training_records, epoch)
            epoch_pair_path = self.run_dir / "pair_lists" / f"train_epoch_{epoch:02d}.jsonl"
            _jsonl_dump(epoch_pair_path, active)
            pair_counts = Counter(record.pair_type for record in active)
            dataset = PairDataset(active, self.config["preprocessing"], self.config["loss"]["synthetic_weight"])
            positive, negative = indices_for_balance(active)
            sampler = BalancedBatchSampler(positive, negative, int(training["batch_size"]),
                                            float(training["positive_fraction"]),
                                            int(training["seed"]),
                                            {index: record.pair_type for index, record in enumerate(active)
                                             if record.label == 0.0})
            sampler.set_epoch(epoch)
            loader = DataLoader(dataset, batch_sampler=sampler,
                                num_workers=int(training["num_workers"]))
            self.model.train()
            losses = []
            observed_batch_counts = []
            for batch in loader:
                self.optimizer.zero_grad(set_to_none=True)
                z1, z2 = self.model(batch["image1"].to(self.device), batch["image2"].to(self.device))
                distance = self.model.compute_distance(z1, z2)
                labels = batch["label"].to(self.device)
                weights = batch["weight"].to(self.device)
                loss = self.loss_fn(distance, labels, epoch=epoch, weights=weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(training["gradient_clip"]))
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
                observed_batch_counts.append(Counter(map(str, batch["pair_type"])))
                required = self.curriculum.get_allowed_negative_types(epoch)
                if "synthetic" in required and "synthetic" not in observed_batch_counts[-1]:
                    raise RuntimeError("Stage 3 batch omitted synthetic hard negatives")
            if not losses:
                raise RuntimeError("Training produced no balanced batches")

            raw_validation = infer_records(self.model, validation_records, self.config, self.device)
            metrics = evaluate_biometric_metrics(
                raw_validation["label"], raw_validation["distance"], raw_validation["pair_type"],
                int(self.config["evaluation"]["num_thresholds"]),
                float(self.config["evaluation"]["threshold_padding"]),
            )
            validation_dir = self.run_dir / "validation" / f"epoch_{epoch:02d}"
            save_raw_scores(str(validation_dir / "raw_scores.npz"), raw_validation["distance"],
                            raw_validation["label"], raw_validation["pair_type"],
                            raw_validation["pair_id"], raw_validation["writer_id"])
            _json_dump(validation_dir / "metrics.json", metrics)
            with torch.no_grad():
                val_distance = torch.tensor(raw_validation["distance"], dtype=torch.float32, device=self.device)
                val_labels = torch.tensor(raw_validation["label"], dtype=torch.float32, device=self.device)
                validation_loss = float(self.loss_fn(val_distance, val_labels, epoch=epoch).cpu())
            candidate = {
                "epoch": epoch, "validation_skilled_eer": metrics["skilled"]["EER"],
                "validation_combined_eer": metrics["global"]["EER"],
                "validation_loss": validation_loss,
            }
            row = {
                **candidate, "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "margin": self.loss_fn.get_margin(epoch), "curriculum_stage": self.curriculum.get_stage(epoch),
                "training_loss": float(np.mean(losses)), "active_pair_counts": dict(pair_counts),
                "observed_batch_counts": [dict(counts) for counts in observed_batch_counts],
            }
            self.history.append(row)
            checkpoint_path = self.run_dir / "checkpoints" / f"epoch_{epoch:02d}.pth"
            metadata = {
                "experiment_id": self.config["experiment"]["id"], "epoch": epoch,
                "dataset": self.config["experiment"]["dataset"], "fold": self.split.get("fold", self.split.get("seed")),
                "seed": int(training["seed"]),
                "git_commit": self.config.get("_runtime_git_commit", get_local_git_commit()),
                "config": {key: value for key, value in self.config.items() if not key.startswith("_")},
                "config_sha256": self.config["_resolved"]["sha256"],
                "train_writers": self.split["train_writers"],
                "validation_writers": self.split["val_writers"], "test_writers": self.split["test_writers"],
                "validation_metrics": candidate,
                "selection_criterion": dict(self.config["checkpoint_selection"]),
                "optimizer_state": None, "scheduler_state": None,
                "parameter_counts": self.model.get_parameter_summary(),
                "artifact_hashes": {
                    "train_epoch_pair_list": compute_file_sha256(str(epoch_pair_path)),
                    "validation_pair_list": compute_file_sha256(
                        str(self.run_dir / "pair_lists" / "validation.jsonl")),
                    "dataset_inventory": compute_file_sha256(
                        str(self.run_dir / "dataset_inventory.json")),
                    "environment": compute_file_sha256(str(self.run_dir / "environment.json")),
                },
                "pretrained_sha256": self.config["model"]["pretrained_sha256"],
                "rng_states": {"python": random.getstate(), "numpy": np.random.get_state(),
                               "torch_cpu": torch.get_rng_state()},
            }
            save_canonical_checkpoint(self.model, self.optimizer, str(checkpoint_path), metadata, self.scheduler)
            if checkpoint_is_better(candidate, best, self.config["checkpoint_selection"]):
                best, best_path = candidate, checkpoint_path
            if self.scheduler is not None:
                self.scheduler.step()
        if best_path is None or best is None:
            raise RuntimeError("No checkpoint was selected")
        selected = self.run_dir / "checkpoint_selected.pth"
        shutil.copy2(best_path, selected)
        selected_hash = compute_file_sha256(str(selected))
        (selected.with_suffix(selected.suffix + ".sha256")).write_text(selected_hash + "\n", encoding="utf-8")
        _json_dump(self.run_dir / "selection.json", {
            "criterion": self.config["checkpoint_selection"], "selected": best,
            "selected_checkpoint": str(selected), "checkpoint_sha256": selected_hash,
            "test_metrics_used": False,
        })
        self._write_history()
        return selected, best

    def _write_history(self) -> None:
        path = self.run_dir / "training_history.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        scalar_fields = ["epoch", "learning_rate", "margin", "curriculum_stage", "training_loss",
                         "validation_loss", "validation_skilled_eer", "validation_combined_eer"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=scalar_fields)
            writer.writeheader()
            for row in self.history:
                writer.writerow({key: row[key] for key in scalar_fields})
        for filename, fields in (
            ("learning_rate_history.csv", ["epoch", "learning_rate"]),
            ("margin_history.csv", ["epoch", "margin"]),
        ):
            with (self.run_dir / filename).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for row in self.history:
                    writer.writerow({key: row[key] for key in fields})
        _mapping_jsonl_dump(self.run_dir / "curriculum_history.jsonl", self.history)


def run_canonical_experiment(
    repo_root: str, config_path: str, split_path: Optional[str] = None, smoke: bool = False,
    output_root: Optional[str] = None, command_line: Optional[List[str]] = None,
    experiment_id_override: Optional[str] = None,
    config_overrides: Optional[Mapping[str, Any]] = None,
    variant_kind: Optional[str] = None, variant_id: Optional[str] = None,
    evaluation_scope: str = "final_test",
    transfer_regime: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    repo = Path(repo_root).resolve()
    original_config_path = Path(config_path).resolve()
    config = load_canonical_config(str(original_config_path))
    if config_overrides:
        if not variant_kind or not variant_id:
            raise ValueError("Variant overrides require variant_kind and variant_id")
        config = apply_config_overrides(config, config_overrides, variant_kind, variant_id)
    if smoke:
        config = smoke_config(config)
    elif bool(config["provenance"]["require_clean_git"]):
        assert_clean_git(str(repo))
    config["_runtime_git_commit"] = get_local_git_commit(str(repo))
    if config["provenance"]["hash_algorithm"] != "sha256":
        raise ValueError("Canonical provenance hash_algorithm must be sha256")
    if experiment_id_override:
        config["experiment"]["id"] = str(experiment_id_override)
    seed_everything(int(config["training"]["seed"]), bool(config["training"]["deterministic_algorithms"]))
    start_time = utc_now()
    run_token = start_time.replace(":", "").replace("+", "_").replace(".", "_")
    root = Path(output_root).resolve() if output_root else repo / config["experiment"]["output_root"]
    run_dir = root / ("smoke_" + run_token if smoke else run_token)
    if run_dir.exists() and bool(config["provenance"]["forbid_output_overwrite"]):
        raise RuntimeError(f"Refusing to overwrite canonical output: {run_dir}")
    run_dir.mkdir(parents=True)
    resolved_config_path = run_dir / "resolved_config.yaml"
    resolved_config_path.write_text(
        yaml.safe_dump({key: value for key, value in config.items() if not key.startswith("_")}, sort_keys=False),
        encoding="utf-8")
    config["_resolved"] = {"path": str(resolved_config_path),
                           "sha256": compute_file_sha256(str(resolved_config_path))}
    if bool(config["provenance"]["save_config_snapshot"]):
        shutil.copy2(original_config_path, run_dir / "canonical_config_snapshot.yaml")

    target_split_path: Optional[Path] = None
    target_split: Optional[Dict[str, Any]] = None
    target_corpus: Optional[Dict[str, Dict[str, List[str]]]] = None
    if smoke:
        split, corpus = create_smoke_fixture(run_dir / "fixture", config)
        actual_split_path = run_dir / "smoke_split.json"
        _json_dump(actual_split_path, split)
    else:
        if split_path is None:
            raise ValueError("A canonical split file is required for benchmark execution")
        actual_split_path = (repo / split_path).resolve() if not Path(split_path).is_absolute() else Path(split_path)
        split = load_split(str(actual_split_path))
        if transfer_regime is None:
            corpus = load_corpus(config, repo)
            if evaluation_scope == "validation_only":
                corpus = _restrict_corpus(corpus, [*split["train_writers"], *split["val_writers"]])
        else:
            profiles = config["data"]["profiles"]
            source_name = str(transfer_regime["source"])
            target_name = str(transfer_regime["target"])
            corpus = load_corpus(config, repo, profiles[source_name])
            raw_target_path = Path(str(transfer_regime["target_split_path"]))
            target_split_path = ((repo / raw_target_path).resolve() if not raw_target_path.is_absolute()
                                 else raw_target_path.resolve())
            target_split = load_split(str(target_split_path))
            target_corpus = load_corpus(config, repo, profiles[target_name])
            limit = transfer_regime.get("source_writer_limit")
            if limit is not None:
                limit = int(limit)
                candidates = sorted(map(str, split["train_writers"]))
                if limit > len(candidates):
                    raise RuntimeError(
                        f"Transfer source_writer_limit={limit} exceeds inner-training writers={len(candidates)}")
                rng = np.random.default_rng(int(split.get("training_seed", split.get("seed", 42))))
                rng.shuffle(candidates)
                split = dict(split)
                split["train_writers"] = candidates[:limit]
                split["counts"] = dict(split["counts"])
                split["counts"]["train"] = limit
            _json_dump(run_dir / "transfer_regime.json", {
                **dict(transfer_regime), "source_train_writers": split["train_writers"],
                "source_validation_writers": split["val_writers"],
                "target_test_writers": target_split["test_writers"], "adaptation": "none",
            })
    actual_seed = int(split.get("training_seed", split.get("seed", config["training"]["seed"])))
    config["training"]["seed"] = actual_seed
    seed_everything(actual_seed, bool(config["training"]["deterministic_algorithms"]))
    resolved_config_path.write_text(
        yaml.safe_dump({key: value for key, value in config.items() if not key.startswith("_")},
                       sort_keys=False), encoding="utf-8")
    config["_resolved"] = {"path": str(resolved_config_path),
                           "sha256": compute_file_sha256(str(resolved_config_path))}
    _json_dump(run_dir / "protocol.json", {
        "protocol_version": config["protocol_version"],
        "method_document": "docs/CANONICAL_METHOD_V1.md",
        "protocol_document": "docs/CANONICAL_PROTOCOL_V1.md",
    })
    _json_dump(run_dir / "git.json", {"commit": get_local_git_commit(str(repo)),
                                       "status_porcelain": get_git_status(str(repo))})
    _json_dump(run_dir / "environment.json", capture_environment_specifications())
    _json_dump(run_dir / "writer_split.json", split)
    inventory_corpora = [(str(config["experiment"]["dataset"]), corpus)]
    if target_corpus is not None and transfer_regime is not None:
        inventory_corpora.append((str(transfer_regime["target"]), target_corpus))
        _json_dump(run_dir / "target_writer_split.json", target_split)
    _json_dump(run_dir / "dataset_inventory.json", _dataset_inventory(repo, inventory_corpora))

    if bool(config["synthesis"]["enabled"]):
        selected_synthetic = generate_selected_synthetics(
            corpus, split["train_writers"], config, run_dir / "synthesis")
        training_negative_types = ("random", "skilled", "synthetic")
    else:
        selected_synthetic = {}
        training_negative_types = ("random", "skilled")
        _mapping_jsonl_dump(run_dir / "synthesis" / "all_candidates.jsonl", [])
        _mapping_jsonl_dump(run_dir / "synthesis" / "selected.jsonl", [])
    pair_count = int(config["smoke"]["pairs_per_type_per_writer"] if smoke
                     else config["data"]["train_pairs_per_writer"])
    training_records = build_pair_records(
        corpus["genuine"], corpus["skilled"], split["train_writers"], pair_count,
        "train", int(config["training"]["seed"]),
        training_negative_types, selected_synthetic)
    validation_count = int(config["smoke"]["pairs_per_type_per_writer"] if smoke
                           else config["data"]["validation_pairs_per_type_per_writer"])
    test_count = int(config["smoke"]["pairs_per_type_per_writer"] if smoke
                     else config["data"]["test_pairs_per_type_per_writer"])
    validation_records = build_pair_records(
        corpus["genuine"], corpus["skilled"], split["val_writers"], validation_count,
        "validation", int(config["training"]["seed"]) + 100, ("random", "skilled"))
    test_source = target_corpus or corpus
    test_writers = target_split["test_writers"] if target_split is not None else split["test_writers"]
    test_records = [] if evaluation_scope == "validation_only" else build_pair_records(
        test_source["genuine"], test_source["skilled"], test_writers, test_count,
        "test", int(config["training"]["seed"]) + 200, ("random", "skilled"))
    _jsonl_dump(run_dir / "pair_lists" / "train.jsonl", training_records)
    _jsonl_dump(run_dir / "pair_lists" / "validation.jsonl", validation_records)
    if evaluation_scope == "final_test":
        _jsonl_dump(run_dir / "pair_lists" / "test.jsonl", test_records)

    model = build_model_from_config(config, smoke=smoke)
    _json_dump(run_dir / "model_metadata.json", {
        "smoke_model": bool(smoke), "parameter_counts": model.get_parameter_summary(),
        "canonical_backbone": config["model"]["backbone"], "pretrained_required_for_full_run": True,
        "pretrained_source": config["model"]["pretrained_source"],
        "pretrained_sha256": config["model"]["pretrained_sha256"],
        "pretrained_identity_verified": False if smoke else (
            model.get_pretrained_backbone_sha256() == config["model"]["pretrained_sha256"]),
    })
    device = torch.device("cuda" if torch.cuda.is_available() and not smoke else "cpu")
    trainer_split = dict(split)
    if target_split is not None:
        target_name = str(transfer_regime["target"])
        trainer_split["test_writers"] = [f"{target_name}:{writer}" for writer in test_writers]
    trainer = CanonicalTrainer(model, config, trainer_split, run_dir, device)
    checkpoint, selection = trainer.fit(training_records, validation_records)

    load_model_checkpoint(model, str(checkpoint), map_location=str(device), require_canonical=True)
    if evaluation_scope == "final_test":
        raw_test = infer_records(model, test_records, config, device)
        raw_path = run_dir / "test" / "raw_scores.npz"
        save_raw_scores(str(raw_path), raw_test["distance"], raw_test["label"], raw_test["pair_type"],
                        raw_test["pair_id"], raw_test["writer_id"])
        metrics = evaluate_biometric_metrics(raw_test["label"], raw_test["distance"], raw_test["pair_type"],
                                             int(config["evaluation"]["num_thresholds"]),
                                             float(config["evaluation"]["threshold_padding"]))
        metrics_path = run_dir / "test" / "metrics.json"
        _json_dump(metrics_path, metrics)
    elif evaluation_scope == "validation_only":
        selected_epoch = int(selection["epoch"])
        raw_path = run_dir / "validation" / f"epoch_{selected_epoch:02d}" / "raw_scores.npz"
        metrics_path = run_dir / "validation" / f"epoch_{selected_epoch:02d}" / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        raise ValueError("evaluation_scope must be final_test or validation_only")

    audit_path = raw_path.parent / "audit_metrics.json"
    audit_script = repo / "scripts" / "audit_metrics.py"
    audit_command = [sys.executable, str(audit_script), "--raw-scores", str(raw_path),
                     "--metrics", str(metrics_path), "--num-thresholds",
                     str(config["evaluation"]["num_thresholds"]), "--tolerance",
                     str(config["evaluation"]["audit_tolerance"]),
                     "--threshold-padding", str(config["evaluation"]["threshold_padding"]),
                     "--output", str(audit_path)]
    subprocess.run(audit_command, cwd=str(repo), check=True)

    end_time = utc_now()
    experiment_id = f"{config['experiment']['id']}-{run_token}"
    manifest = build_run_manifest(
        experiment_id, config["experiment"]["dataset"], split.get("fold", split.get("seed")),
        int(config["training"]["seed"]), str(resolved_config_path), str(actual_split_path),
        str(checkpoint), start_time, end_time, command_line, repo_path=str(repo))
    manifest["smoke"] = bool(smoke)
    manifest["base_config_path"] = str(original_config_path)
    manifest["base_config_sha256"] = compute_file_sha256(str(original_config_path))
    manifest["evaluation_scope"] = evaluation_scope
    if config.get("variant"):
        manifest["variant"] = config["variant"]
    if transfer_regime is not None and target_split_path is not None:
        manifest["transfer"] = {
            **dict(transfer_regime), "target_split_file": str(target_split_path),
            "target_split_sha256": compute_file_sha256(str(target_split_path)), "adaptation": "none",
        }
    manifest["raw_scores"] = str(raw_path)
    manifest["raw_scores_sha256"] = compute_file_sha256(str(raw_path))
    manifest["metrics"] = str(metrics_path)
    manifest["metrics_sha256"] = compute_file_sha256(str(metrics_path))
    manifest["raw_score_schema"] = ["distance", "label", "pair_type", "pair_id", "writer_id"]
    manifest["dataset_inventory"] = str(run_dir / "dataset_inventory.json")
    manifest["dataset_inventory_sha256"] = compute_file_sha256(str(run_dir / "dataset_inventory.json"))
    manifest_path = run_dir / "run_manifest.json"
    _json_dump(manifest_path, manifest)
    provenance_base = (root.parent / "manifests") if smoke and output_root else (
        repo / config["provenance"]["manifest_root"])
    provenance_path = provenance_base / f"{experiment_id}.json"
    write_manifest(manifest, str(provenance_path))
    registry_path = root.parent / "registry.json"
    registry = []
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry.append({
        "experiment_id": experiment_id, "manifest": str(provenance_path),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "raw_scores_sha256": manifest["raw_scores_sha256"], "smoke": bool(smoke),
    })
    _json_dump(registry_path, registry)
    hash_manifest_path = _write_and_verify_hash_manifest(run_dir)
    _json_dump(run_dir / "run_status.json", {
        "status": "COMPLETE", "smoke": bool(smoke),
        "evaluation_scope": evaluation_scope,
        "test_evaluated_after_checkpoint_lock": evaluation_scope == "final_test",
        "independent_metric_audit": "PASS", "selected_epoch": selection["epoch"],
        "hash_manifest_verified": True,
        "hash_manifest_sha256": compute_file_sha256(str(hash_manifest_path)),
    })
    return {"status": "COMPLETE", "smoke": bool(smoke), "run_dir": str(run_dir),
            "manifest": str(provenance_path), "checkpoint": str(checkpoint),
            "raw_scores": str(raw_path), "metrics": metrics, "registry": str(registry_path)}
