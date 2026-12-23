"""Data preprocessing, augmentation, and DataLoader utilities for BDNeuro-MRI.

This module prepares raw clinical MRI images (grayscale, RGB, or RGBA) for the
Swin Transformer pipeline. It defines deterministic 3-channel RGB loading,
separates training-only geometric augmentations from untouched validation/test
preprocessing, validates identical class ordering across all three splits, and
constructs reproducible PyTorch DataLoaders.
"""

# ---------------------------------------------------------------------------
# Block 1: Imports and Shared Configuration Constants
# ---------------------------------------------------------------------------
# Import standard libraries, NumPy, PyTorch DataLoader utilities, Pillow for
# image decoding, torchvision transforms/datasets, and all preprocessing
# constants centralized in `src/config.py`.
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from src.config import (
    AFFINE_SCALE,
    AFFINE_TRANSLATE,
    HFLIP_PROB,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ROTATION_DEGREES,
)


# ---------------------------------------------------------------------------
# Block 2: Safe 3-Channel RGB Image Loader
# ---------------------------------------------------------------------------
# Clinical MRI scans may be stored as 1-channel grayscale (`L`), 3-channel RGB,
# or 4-channel RGBA files. Opening the file in a context manager avoids file
# descriptor leaks and `convert("RGB")` guarantees every image has exactly
# 3 channels matching Swin Transformer's pretrained patch-embedding layer.
def rgb_pil_loader(path: str) -> Image.Image:
    """Load grayscale or RGB MRI slices consistently as 3-channel RGB."""
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


# ---------------------------------------------------------------------------
# Block 3: Training and Evaluation Preprocessing Pipelines
# ---------------------------------------------------------------------------
# Builds two distinct `transforms.Compose` pipelines:
#   1. `train_transform`: Resizes to 224x224 via Bicubic interpolation, applies
#      anatomically safe geometric augmentations (random horizontal flip p=0.5,
#      ±15° rotation with black padding, ±8% translation and 0.95-1.05 zoom),
#      converts pixels to [0, 1] tensors, and normalizes with ImageNet stats.
#   2. `eval_transform`: Deterministic resize + tensor conversion + ImageNet
#      normalization only, keeping validation and held-out test scans untouched.
def get_transforms(
    image_size: int = IMAGE_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build training and evaluation image transforms matching the proposal pipeline.

    - Resize scans to 224x224 pixels
    - Apply channel-wise ImageNet intensity normalization
    - Apply training-only augmentation (horizontal flips, mild rotations, affine shifts)
    - Keep validation and test splits untouched
    """
    # Training pipeline with online data augmentation to prevent overfitting
    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=HFLIP_PROB),
            transforms.RandomRotation(
                degrees=ROTATION_DEGREES,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=AFFINE_TRANSLATE,
                scale=AFFINE_SCALE,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    # Validation, held-out test, and inference pipeline (strictly deterministic)
    eval_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


# ---------------------------------------------------------------------------
# Block 4: Deterministic Multi-Process Worker Seeding
# ---------------------------------------------------------------------------
# When `DataLoader` spawns background worker processes (`num_workers > 0`),
# each worker needs its own deterministic NumPy and Python RNG state derived
# from PyTorch's per-worker initial seed so augmentations are reproducible.
def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Block 5: Single Split ImageFolder Loader
# ---------------------------------------------------------------------------
# Verifies that `<data_dir>/<split>` (`train`, `val`, or `test`) exists on disk
# and wraps it in `torchvision.datasets.ImageFolder` using `rgb_pil_loader` so
# subfolder names automatically map to alphabetical integer class indices.
def load_split_dataset(
    data_dir: Path,
    split: str,
    transform: transforms.Compose,
) -> datasets.ImageFolder:
    """Load a single ImageFolder split ('train', 'val', or 'test')."""
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Expected split directory not found: {split_dir}")
    return datasets.ImageFolder(
        root=str(split_dir),
        transform=transform,
        loader=rgb_pil_loader,
    )


# ---------------------------------------------------------------------------
# Block 6: Reproducible Train / Validation / Test DataLoader Factory
# ---------------------------------------------------------------------------
# Loads all three BDNeuro-MRI splits, checks that their class subfolder lists
# match identically (preventing silent label-index mismatches), configures GPU
# pinned memory and a seeded shuffling generator, and constructs DataLoaders.
# Validation and test loaders double the batch size because no gradients are
# stored during evaluation.
def build_dataloaders(
    data_dir: Path,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, DataLoader], Dict[str, datasets.ImageFolder]]:
    """Create deterministic train, val, and test DataLoaders for BDNeuro-MRI."""
    # Construct separate training (augmented) and evaluation (clean) transforms
    train_tf, eval_tf = get_transforms(image_size=image_size)

    # Instantiate ImageFolder datasets for all three stratified splits
    ds_dict: Dict[str, datasets.ImageFolder] = {
        "train": load_split_dataset(data_dir, "train", train_tf),
        "val": load_split_dataset(data_dir, "val", eval_tf),
        "test": load_split_dataset(data_dir, "test", eval_tf),
    }

    # Guard against accidental folder naming or missing-class mismatches
    if not (ds_dict["train"].classes == ds_dict["val"].classes == ds_dict["test"].classes):
        raise ValueError(
            "Class folders differ across splits: "
            f"train={ds_dict['train'].classes}, "
            f"val={ds_dict['val'].classes}, "
            f"test={ds_dict['test'].classes}"
        )

    # Enable fast host-to-GPU memory transfers when CUDA is available and seed
    # the training batch shuffler for exact run-to-run reproducibility
    pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Assemble DataLoaders: shuffle training only; keep val/test ordered
    loaders: Dict[str, DataLoader] = {
        "train": DataLoader(
            ds_dict["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            worker_init_fn=_seed_worker,
            generator=generator,
            persistent_workers=num_workers > 0,
        ),
        "val": DataLoader(
            ds_dict["val"],
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        ),
        "test": DataLoader(
            ds_dict["test"],
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        ),
    }
    return loaders, ds_dict


# ---------------------------------------------------------------------------
# Block 7: Optional Inverse-Frequency Class Weights Calculator
# ---------------------------------------------------------------------------
# Computes balanced class weights w_c = N / (K * N_c) normalized to mean 1.0
# so minority classes (such as `no_tumor`) can optionally receive stronger loss
# weight when `--class-weights` is enabled during training.
def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights from a dataset."""
    targets = np.array(dataset.targets)
    num_classes = len(dataset.classes)
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    weights = len(targets) / (num_classes * np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Block 8: Per-Split Class Distribution Summary Helper
# ---------------------------------------------------------------------------
# Tallies the exact number of MRI images per diagnostic category and total
# count across `train`, `val`, and `test` for logging and `config.json` export.
def summarize_datasets(ds_dict: Dict[str, datasets.ImageFolder]) -> Dict[str, Dict[str, int]]:
    """Return per-split and per-class sample counts."""
    summary: Dict[str, Dict[str, int]] = {}
    for split, ds in ds_dict.items():
        counts = np.bincount(ds.targets, minlength=len(ds.classes))
        split_counts = {cls: int(counts[idx]) for idx, cls in enumerate(ds.classes)}
        split_counts["total"] = int(len(ds))
        summary[split] = split_counts
    return summary
