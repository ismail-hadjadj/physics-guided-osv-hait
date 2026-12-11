"""
CEDAR dataset loader and pair constructor.
"""

import os
import glob
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from osv.datasets.pairs import SignaturePairRecord


class CEDARDataset(Dataset):
    """
    CEDAR Offline Signature Dataset:
        55 writers: 24 genuine signatures + 24 skilled forgeries per writer.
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
        
        self.org_dir = os.path.join(root_dir, "full_org")
        self.forg_dir = os.path.join(root_dir, "full_forg")
        
        self.allowed_writers = set([str(w) for w in writers]) if writers else None
        self._index_signatures()
        self.samples = [
            {"path": path, "writer_id": writer, "kind": kind}
            for kind, groups in (("genuine", self.genuine_by_writer), ("skilled", self.forgery_by_writer))
            for writer, paths in sorted(groups.items())
            for path in sorted(paths)
        ]
        
    def _index_signatures(self):
        self.genuine_by_writer = {}
        self.forgery_by_writer = {}
        
        if not os.path.exists(self.org_dir):
            return
            
        for f in sorted(os.listdir(self.org_dir)):
            if not f.lower().endswith((".png", ".jpg", ".tif")):
                continue
            # Format: original_W_N.png
            parts = os.path.splitext(f)[0].split("_")
            if len(parts) >= 2:
                w_id = parts[1]
                if self.allowed_writers and w_id not in self.allowed_writers:
                    continue
                self.genuine_by_writer.setdefault(w_id, []).append(os.path.join(self.org_dir, f))
                
        if os.path.exists(self.forg_dir):
            for f in sorted(os.listdir(self.forg_dir)):
                if not f.lower().endswith((".png", ".jpg", ".tif")):
                    continue
                # Format: forgeries_W_N.png
                parts = os.path.splitext(f)[0].split("_")
                if len(parts) >= 2:
                    w_id = parts[1]
                    if self.allowed_writers and w_id not in self.allowed_writers:
                        continue
                    self.forgery_by_writer.setdefault(w_id, []).append(os.path.join(self.forg_dir, f))
                    
    def load_tensor(self, img_path: str) -> torch.Tensor:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        img = cv2.resize(img, self.img_size)
        # Invert: ink=1, background=0
        inv = 255 - img
        # Replicate 3 RGB channels
        rgb = np.repeat(inv[:, :, None], 3, axis=2)
        return self.transform(rgb)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        return {**sample, "image": self.load_tensor(sample["path"])}
