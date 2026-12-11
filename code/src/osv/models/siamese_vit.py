"""Siamese Vision Transformer and explicit non-publication smoke encoder."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseViT(nn.Module):
    def __init__(self, model_name: str = "vit_tiny_patch16_224", pretrained: bool = True,
                 embedding_dim: int = 128, freeze_blocks: int = 4,
                 use_l2_norm: bool = True, dropout: float = 0.10):
        super().__init__()
        self.use_l2_norm = bool(use_l2_norm)
        self.embedding_dim = int(embedding_dim)
        self.freeze_blocks = int(freeze_blocks)
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        backbone_dim = self.backbone.num_features
        self.projection_head = nn.Sequential(
            nn.Linear(backbone_dim, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(p=float(dropout)), nn.Linear(256, embedding_dim),
        )
        if freeze_blocks > 0:
            self._apply_prefix_freezing(freeze_blocks)

    def _apply_prefix_freezing(self, freeze_blocks: int) -> None:
        for parameter in self.backbone.patch_embed.parameters():
            parameter.requires_grad = False
        self.backbone.cls_token.requires_grad = False
        self.backbone.pos_embed.requires_grad = False
        for index in range(min(freeze_blocks, len(self.backbone.blocks))):
            for parameter in self.backbone.blocks[index].parameters():
                parameter.requires_grad = False

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone(image)

    def forward_one(self, image: torch.Tensor) -> torch.Tensor:
        embedding = self.projection_head(self.forward_features(image))
        return F.normalize(embedding, p=2, dim=-1) if self.use_l2_norm else embedding

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_one(x1), self.forward_one(x2)

    def compute_distance(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return torch.norm(z1 - z2, p=2, dim=-1)

    def get_parameter_summary(self) -> Dict[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable,
                "frozen_parameters": total - trainable,
                "trainable_percentage": (trainable / total) * 100.0 if total else 0.0}

    def get_pretrained_backbone_sha256(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.backbone.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()


class TinySmokeSiamese(nn.Module):
    """Non-publication fixture encoder used only by the explicit --smoke path."""
    def __init__(self, embedding_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(), nn.Linear(8 * 4 * 4, embedding_dim), nn.Dropout(dropout),
        )

    def forward_one(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(image), p=2, dim=-1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_one(x1), self.forward_one(x2)

    def compute_distance(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return torch.norm(z1 - z2, p=2, dim=-1)

    def get_parameter_summary(self) -> Dict[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable,
                "frozen_parameters": total - trainable,
                "trainable_percentage": 100.0 if total else 0.0}


def build_model_from_config(config: Dict[str, Any], smoke: bool = False) -> nn.Module:
    """Build the declared model; pretrained failures or identity mismatches are fatal."""
    model_cfg = config["model"]
    if smoke:
        if config["smoke"]["model"] != "tiny_conv":
            raise ValueError("Unknown smoke model")
        return TinySmokeSiamese(int(model_cfg["embedding_dim"]), float(model_cfg["dropout"]))
    is_variant = "variant" in config
    if not is_variant and not all([model_cfg["freeze_patch_embedding"], model_cfg["freeze_cls_token"],
                                   model_cfg["freeze_position_embedding"]]):
        raise ValueError("Canonical v1 requires all prefix token/embedding freezes")
    try:
        model = SiameseViT(
            model_name=model_cfg["backbone"], pretrained=bool(model_cfg["pretrained"]),
            embedding_dim=int(model_cfg["embedding_dim"]),
            freeze_blocks=int(model_cfg["freeze_depth"]),
            use_l2_norm=bool(model_cfg["l2_normalization"]), dropout=float(model_cfg["dropout"]),
        )
        if not bool(model_cfg["freeze_patch_embedding"]):
            for parameter in model.backbone.patch_embed.parameters():
                parameter.requires_grad = True
        if not bool(model_cfg["freeze_cls_token"]):
            model.backbone.cls_token.requires_grad = True
        if not bool(model_cfg["freeze_position_embedding"]):
            model.backbone.pos_embed.requires_grad = True
        resolved_source = str(model.backbone.pretrained_cfg.get("hf_hub_id", ""))
        resolved_hash = model.get_pretrained_backbone_sha256()
        if resolved_source != str(model_cfg["pretrained_source"]):
            raise RuntimeError(f"Pretrained source mismatch: {resolved_source}")
        if resolved_hash != str(model_cfg["pretrained_sha256"]):
            raise RuntimeError(f"Pretrained backbone hash mismatch: {resolved_hash}")
        return model
    except Exception as exc:
        raise RuntimeError("Canonical ImageNet pretrained weights failed identity verification; fallback is forbidden") from exc
