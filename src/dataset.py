"""Data preprocessing, augmentation, and DataLoader utilities for BDNeuro-MRI."""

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

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def rgb_pil_loader(path: str) -> Image.Image:
    """Load grayscale or RGB MRI slices consistently as 3-channel RGB."""
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def get_transforms(
    image_size: int = IMAGE_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build training and evaluation image transforms matching the proposal pipeline.

    - Resize scans to 224x224 pixels
    - Apply channel-wise ImageNet intensity normalization
    - Apply training-only augmentation (horizontal flips, mild rotations, affine shifts)
    - Keep validation and test splits untouched
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(
                degrees=15, interpolation=InterpolationMode.BILINEAR, fill=0
            ),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.08, 0.08),
                scale=(0.95, 1.05),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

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


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


def build_dataloaders(
    data_dir: Path,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 16,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, DataLoader], Dict[str, datasets.ImageFolder]]:
    """Create deterministic train, val, and test DataLoaders for BDNeuro-MRI."""
    train_tf, eval_tf = get_transforms(image_size=image_size)

    ds_dict: Dict[str, datasets.ImageFolder] = {
        "train": load_split_dataset(data_dir, "train", train_tf),
        "val": load_split_dataset(data_dir, "val", eval_tf),
        "test": load_split_dataset(data_dir, "test", eval_tf),
    }

    if not (ds_dict["train"].classes == ds_dict["val"].classes == ds_dict["test"].classes):
        raise ValueError(
            "Class folders differ across splits: "
            f"train={ds_dict['train'].classes}, "
            f"val={ds_dict['val'].classes}, "
            f"test={ds_dict['test'].classes}"
        )

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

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


def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights from a dataset."""
    targets = np.array(dataset.targets)
    num_classes = len(dataset.classes)
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    weights = len(targets) / (num_classes * np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def summarize_datasets(ds_dict: Dict[str, datasets.ImageFolder]) -> Dict[str, Dict[str, int]]:
    """Return per-split and per-class sample counts."""
    summary: Dict[str, Dict[str, int]] = {}
    for split, ds in ds_dict.items():
        counts = np.bincount(ds.targets, minlength=len(ds.classes))
        split_counts = {cls: int(counts[idx]) for idx, cls in enumerate(ds.classes)}
        split_counts["total"] = int(len(ds))
        summary[split] = split_counts
    return summary
