"""Canonical pair records, deterministic construction, and balanced batching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


@dataclass(frozen=True)
class SignaturePairRecord:
    img1_path: str
    img2_path: str
    label: float
    pair_type: str
    writer_id: str
    pair_id: str = ""
    writer_id_2: str = ""
    split: str = ""
    seed: int = 0
    img1_sha256: str = ""
    img2_sha256: str = ""
    synthesis_manifest_id: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def preprocess_signature(path: str, config: Mapping[str, object]) -> torch.Tensor:
    if not bool(config["grayscale"]):
        raise ValueError("Canonical preprocessing requires grayscale=true")
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not decode signature image: {path}")
    height, width = map(int, config["input_size"])
    interpolation_name = str(config["interpolation"])
    if interpolation_name != "bilinear":
        raise ValueError(f"Unsupported canonical interpolation: {interpolation_name}")
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if bool(config["invert"]):
        image = 255 - image
    channels = int(config["channels"])
    if channels != 3:
        raise ValueError("Canonical preprocessing requires three replicated channels")
    array = np.repeat(image[:, :, None], channels, axis=2).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(config["imagenet_mean"], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(config["imagenet_std"], dtype=tensor.dtype).view(3, 1, 1)
    return (tensor - mean) / std


class PairDataset(Dataset):
    def __init__(self, records: Sequence[SignaturePairRecord], preprocessing: Mapping[str, object],
                 synthetic_weight: float = 1.0):
        self.records = list(records)
        self.preprocessing = dict(preprocessing)
        self.synthetic_weight = float(synthetic_weight)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        record = self.records[index]
        return {
            "image1": preprocess_signature(record.img1_path, self.preprocessing),
            "image2": preprocess_signature(record.img2_path, self.preprocessing),
            "label": torch.tensor(record.label, dtype=torch.float32),
            "weight": torch.tensor(self.synthetic_weight if record.pair_type == "synthetic" else 1.0,
                                   dtype=torch.float32),
            "pair_type": record.pair_type,
            "writer_id": record.writer_id,
            "pair_id": record.pair_id,
        }


class BalancedBatchSampler(Sampler[List[int]]):
    """Yield deterministic batches with an exact configurable positive fraction."""
    def __init__(self, positive_indices: Sequence[int], negative_indices: Sequence[int],
                 batch_size: int = 32, positive_fraction: float = 0.5, seed: int = 42,
                 negative_type_by_index: Optional[Mapping[int, str]] = None):
        self.pos_indices = np.asarray(list(positive_indices), dtype=np.int64)
        self.neg_indices = np.asarray(list(negative_indices), dtype=np.int64)
        self.batch_size = int(batch_size)
        self.positive_count = int(round(self.batch_size * float(positive_fraction)))
        self.negative_count = self.batch_size - self.positive_count
        self.seed = int(seed)
        self.epoch = 0
        if self.positive_count <= 0 or self.negative_count <= 0:
            raise ValueError("Every batch must contain positive and negative pairs")
        if len(self.pos_indices) < self.positive_count or len(self.neg_indices) < self.negative_count:
            raise ValueError("Insufficient distinct pairs for one balanced batch; replacement is forbidden")
        self.negative_groups: Dict[str, np.ndarray] = {}
        self.group_counts: Dict[str, int] = {}
        if negative_type_by_index:
            grouped: Dict[str, List[int]] = {}
            for index in self.neg_indices.tolist():
                grouped.setdefault(str(negative_type_by_index[int(index)]), []).append(int(index))
            names = sorted(grouped, key=lambda name: (name != "random", name != "skilled", name))
            base, remainder = divmod(self.negative_count, len(names))
            self.group_counts = {name: base + (position < remainder) for position, name in enumerate(names)}
            if any(count == 0 for count in self.group_counts.values()):
                raise ValueError("Batch negative half is too small to include every active negative type")
            self.negative_groups = {name: np.asarray(grouped[name], dtype=np.int64) for name in names}
            negative_batches = min(len(self.negative_groups[name]) // self.group_counts[name] for name in names)
        else:
            negative_batches = len(self.neg_indices) // self.negative_count
        self.num_batches = min(len(self.pos_indices) // self.positive_count, negative_batches)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        positives = self.pos_indices.copy()
        rng.shuffle(positives)
        if self.negative_groups:
            negative_groups = {name: values.copy() for name, values in self.negative_groups.items()}
            for values in negative_groups.values():
                rng.shuffle(values)
        else:
            negatives = self.neg_indices.copy()
            rng.shuffle(negatives)
        for batch_index in range(self.num_batches):
            p0 = batch_index * self.positive_count
            negative_chunks = []
            if self.negative_groups:
                for name, values in negative_groups.items():
                    count = self.group_counts[name]
                    start = batch_index * count
                    negative_chunks.append(values[start:start + count])
            else:
                n0 = batch_index * self.negative_count
                negative_chunks.append(negatives[n0:n0 + self.negative_count])
            batch = np.concatenate([positives[p0:p0 + self.positive_count], *negative_chunks])
            rng.shuffle(batch)
            yield batch.tolist()

    def __len__(self) -> int:
        return self.num_batches


def _take_cyclic(items: Sequence, count: int) -> List:
    if not items:
        raise ValueError("Cannot construct pairs from an empty candidate list")
    return [items[index % len(items)] for index in range(count)]


@lru_cache(maxsize=None)
def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record(left: str, right: str, label: float, pair_type: str, writer: str,
            pair_id: str, writer_2: str, split_name: str, seed: int,
            synthesis_manifest_id: str = "") -> SignaturePairRecord:
    return SignaturePairRecord(left, right, label, pair_type, writer, pair_id, writer_2,
                               split_name, int(seed), _file_sha256(left), _file_sha256(right),
                               synthesis_manifest_id)


def build_pair_records(
    genuine_by_writer: Mapping[str, Sequence[str]],
    skilled_by_writer: Mapping[str, Sequence[str]],
    writers: Sequence[str],
    pairs_per_type_per_writer: int,
    split_name: str,
    seed: int,
    negative_types: Sequence[str] = ("random", "skilled"),
    synthetic_by_writer: Optional[Mapping[str, Sequence[str]]] = None,
) -> List[SignaturePairRecord]:
    """Materialize auditable pairs without crossing the supplied writer set."""
    rng = np.random.default_rng(seed)
    writer_list = list(map(str, writers))
    if len(writer_list) < 2 and "random" in negative_types:
        raise ValueError("Random negatives require at least two writers in the same split")
    records: List[SignaturePairRecord] = []
    for writer_position, writer in enumerate(writer_list):
        genuine = sorted(map(str, genuine_by_writer.get(writer, [])))
        skilled = sorted(map(str, skilled_by_writer.get(writer, [])))
        positive_candidates = list(combinations(genuine, 2))
        if len(positive_candidates) < pairs_per_type_per_writer:
            raise ValueError(f"Writer {writer} lacks distinct positive pairs")
        rng.shuffle(positive_candidates)
        for index, (left, right) in enumerate(positive_candidates[:pairs_per_type_per_writer]):
            records.append(_record(left, right, 1.0, "positive", writer,
                                   f"{split_name}:positive:{writer}:{index}", writer,
                                   split_name, seed))

        for negative_type in negative_types:
            if negative_type == "skilled":
                candidates = [(left, right) for left in genuine for right in skilled]
                if len(candidates) < pairs_per_type_per_writer:
                    raise ValueError(f"Writer {writer} lacks skilled-negative pairs")
                rng.shuffle(candidates)
                for index, (left, right) in enumerate(candidates[:pairs_per_type_per_writer]):
                    records.append(_record(left, right, 0.0, "skilled", writer,
                                           f"{split_name}:skilled:{writer}:{index}", writer,
                                           split_name, seed))
            elif negative_type == "random":
                other = writer_list[(writer_position + 1) % len(writer_list)]
                candidates = [(left, right) for left in genuine
                              for right in sorted(map(str, genuine_by_writer.get(other, [])))]
                if len(candidates) < pairs_per_type_per_writer:
                    raise ValueError(f"Writer {writer} lacks random-negative pairs")
                rng.shuffle(candidates)
                for index, (left, right) in enumerate(candidates[:pairs_per_type_per_writer]):
                    records.append(_record(left, right, 0.0, "random", writer,
                                           f"{split_name}:random:{writer}:{index}", other,
                                           split_name, seed))
            elif negative_type == "synthetic":
                synthetic = sorted(map(str, (synthetic_by_writer or {}).get(writer, [])))
                candidates = list(zip(_take_cyclic(genuine, len(synthetic)), synthetic))
                if len(candidates) < pairs_per_type_per_writer:
                    raise ValueError(f"Writer {writer} lacks selected synthetic negatives")
                for index, (left, right) in enumerate(candidates[:pairs_per_type_per_writer]):
                    records.append(_record(left, right, 0.0, "synthetic", writer,
                                           f"{split_name}:synthetic:{writer}:{index}", writer,
                                           split_name, seed, Path(right).stem))
            else:
                raise ValueError(f"Unknown negative type: {negative_type}")
    return records


def indices_for_balance(records: Sequence[SignaturePairRecord]) -> tuple[List[int], List[int]]:
    positives = [index for index, record in enumerate(records) if record.label == 1.0]
    negatives = [index for index, record in enumerate(records) if record.label == 0.0]
    return positives, negatives
