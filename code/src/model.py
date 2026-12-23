"""Swin Transformer architecture adaptation for 4-class brain tumor MRI classification.

This module encapsulates model construction and parameter-group partitioning:
  1. Loads an ImageNet-1K pretrained Swin Transformer (`swin_t`, `swin_s`, or
     `swin_b`) from `torchvision.models`.
  2. Replaces the 1,000-class ImageNet head with a regularized 4-class medical
     head: `Dropout(p) -> Linear(in_features, 4)`.
  3. Builds four AdamW optimizer parameter groups implementing differential
     learning rates (faster learning on the new head, gentler fine-tuning on
     the pretrained backbone) and selective weight decay (excluding biases,
     LayerNorm parameters, and Swin's 2D relative position bias tables).
"""

# ---------------------------------------------------------------------------
# Block 1: Imports and Supported Backbone Constants
# ---------------------------------------------------------------------------
# Import OS helpers, typing definitions, PyTorch neural network primitives,
# torchvision model zoo, and project constants from `src/config.py`.
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torchvision import models

from src.config import PROJECT_ROOT, SUPPORTED_MODELS


# ---------------------------------------------------------------------------
# Block 2: Automatic Local Pretrained Weights Cache Detection
# ---------------------------------------------------------------------------
# If a project-local `.torch_cache/` folder exists and `TORCH_HOME` has not
# been manually specified, point PyTorch to it so pretrained ImageNet weights
# are reused offline without re-downloading.
def _configure_torch_cache() -> None:
    """Use project-local .torch_cache automatically if present and TORCH_HOME is unset."""
    local_cache = PROJECT_ROOT / ".torch_cache"
    if "TORCH_HOME" not in os.environ and local_cache.exists():
        os.environ["TORCH_HOME"] = str(local_cache)


# ---------------------------------------------------------------------------
# Block 3: Swin Transformer Backbone Loader & 4-Class Head Adaptation
# ---------------------------------------------------------------------------
# Validates the requested Swin variant (`swin_t`, `swin_s`, or `swin_b`),
# loads its ImageNet-1K pretrained weights (or random weights when
# `pretrained=False`), inspects the backbone's final feature dimension (768 for
# Swin-T/S, 1024 for Swin-B), and replaces `model.head` with a Dropout + Linear
# classifier outputting 4 logits (Glioma, Meningioma, No Tumor, Pituitary).
def build_swin_classifier(
    model_name: str = "swin_t",
    num_classes: int = 4,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Load an ImageNet-pretrained Swin Transformer and adapt its classification head.

    Replaces the 1000-class ImageNet head with:
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    """
    # Validate model variant name against the supported backbone whitelist
    name = model_name.lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}."
        )

    # Configure local pretrained weight cache if available
    _configure_torch_cache()

    # Instantiate the selected torchvision Swin Transformer architecture
    if name == "swin_t":
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_t(weights=weights)
    elif name == "swin_s":
        weights = models.Swin_S_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_s(weights=weights)
    else:  # swin_b
        weights = models.Swin_B_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.swin_b(weights=weights)

    # Replace the 1000-class ImageNet linear head with our regularized 4-class head
    in_features = model.head.in_features
    model.head = nn.Sequential(  # type: ignore[assignment]
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


# ---------------------------------------------------------------------------
# Block 4: Differential Learning-Rate & Selective Weight-Decay Param Groups
# ---------------------------------------------------------------------------
# Partitions all trainable model parameters into four AdamW optimizer groups:
#   1. Backbone weight matrices  -> lr = base_lr,              weight_decay = wd
#   2. Backbone norms/biases/pos -> lr = base_lr,              weight_decay = 0.0
#   3. Head weight matrix        -> lr = base_lr * head_mult,  weight_decay = wd
#   4. Head bias vector          -> lr = base_lr * head_mult,  weight_decay = 0.0
# Giving the newly initialized head a 5x larger LR lets it adapt quickly while
# preserving pretrained Swin features; excluding 1D tensors, LayerNorm weights,
# biases, and `relative_position_bias_table` from weight decay follows Swin's
# original ICCV 2021 optimization recipe and prevents underfitting spatial bias.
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

    # Inspect every trainable tensor and route it to the appropriate bucket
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

    # Assemble non-empty optimizer parameter group dictionaries for AdamW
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


# ---------------------------------------------------------------------------
# Block 5: Model Parameter Counter
# ---------------------------------------------------------------------------
# Counts total and trainable scalar weights in the adapted network so training
# logs and `config.json` record exact model complexity (e.g., 27,522,430 for
# Swin-Tiny with a 4-class head).
def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
