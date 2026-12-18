"""Swin Transformer architecture adaptation for 4-class brain tumor MRI classification."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.config import PROJECT_ROOT, SUPPORTED_MODELS


def _configure_torch_cache() -> None:
    """Use project-local .torch_cache automatically if present and TORCH_HOME is unset."""
    local_cache = PROJECT_ROOT / ".torch_cache"
    if "TORCH_HOME" not in os.environ and local_cache.exists():
        os.environ["TORCH_HOME"] = str(local_cache)


def build_swin_classifier(
    model_name: str = "swin_b",
    num_classes: int = 4,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Load an ImageNet-pretrained Swin Transformer and adapt its classification head.

    Replaces the 1000-class ImageNet head with:
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    """
    name = model_name.lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}."
        )

    _configure_torch_cache()

    if name == "swin_t":
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_t(weights=weights)
    elif name == "swin_s":
        weights = models.Swin_S_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_s(weights=weights)
    else:  # swin_b
        weights = models.Swin_B_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_b(weights=weights)

    in_features = model.head.in_features
    model.head = nn.Sequential(  # type: ignore[assignment]
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_optimizer_param_groups(
    model: nn.Module,
    lr: float,
    head_lr_mult: float = 5.0,
    weight_decay: float = 0.05,
) -> List[Dict]:
    """Create AdamW parameter groups with no weight decay on norms/biases/pos biases
    and optional higher learning rate for the newly initialized classification head.
    """
    backbone_decay: List[nn.Parameter] = []
    backbone_no_decay: List[nn.Parameter] = []
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith("head.")
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "relative_position_bias_table" in name
        )
        if is_head:
            if no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)
        else:
            if no_decay:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)

    param_groups: List[Dict] = []
    if backbone_decay:
        param_groups.append(
            {"params": backbone_decay, "lr": lr, "weight_decay": weight_decay}
        )
    if backbone_no_decay:
        param_groups.append(
            {"params": backbone_no_decay, "lr": lr, "weight_decay": 0.0}
        )
    if head_decay:
        param_groups.append(
            {
                "params": head_decay,
                "lr": lr * head_lr_mult,
                "weight_decay": weight_decay,
            }
        )
    if head_no_decay:
        param_groups.append(
            {"params": head_no_decay, "lr": lr * head_lr_mult, "weight_decay": 0.0}
        )
    return param_groups


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
