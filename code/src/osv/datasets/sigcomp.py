"""
SigComp2011 Dutch & Chinese benchmark dataset loaders.
"""

import os
import glob
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class SigCompDataset(Dataset):
    """
    SigComp2011 Dataset loader for Dutch and Chinese scripts.
    """
    def __init__(
        self,
        root_dir: str,
        writers: List[str] = None,
        img_size: Tuple[int, int] = (224, 224),
        transform = None
    ):
        self.root_dir = root_dir
        self.img_size = img_size
        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.allowed_writers = set([str(w) for w in writers]) if writers else None
        self.samples = []

    def index_from_manifest(self, records: List[Dict[str, Any]]) -> None:
        """Index an explicit official-layout inventory; filename guessing is forbidden."""
        samples = []
        for record in records:
            writer = str(record["writer_id"])
            if self.allowed_writers and writer not in self.allowed_writers:
                continue
            kind = str(record["kind"])
            if kind not in {"genuine", "skilled"}:
                raise ValueError(f"Unknown SigComp sample kind: {kind}")
            path = str(record["path"])
            if not os.path.isabs(path):
                path = os.path.join(self.root_dir, path)
            samples.append({"path": path, "writer_id": writer, "kind": kind})
        self.samples = sorted(samples, key=lambda item: (item["writer_id"], item["kind"], item["path"]))
        
    def load_tensor(self, img_path: str) -> torch.Tensor:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        img = cv2.resize(img, self.img_size)
        inv = 255 - img
        rgb = np.repeat(inv[:, :, None], 3, axis=2)
        return self.transform(rgb)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        return {**sample, "image": self.load_tensor(sample["path"])}
