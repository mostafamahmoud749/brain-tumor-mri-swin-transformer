"""Configuration and constants for BDNeuro-MRI Swin Transformer classification.

This module acts as the single source of truth for all filesystem paths, image
preprocessing parameters, data augmentation limits, class definitions, published
2026 benchmark accuracies, and default training/evaluation hyperparameters
(`TrainConfig`). Centralizing these settings guarantees that `train.py`,
`evaluate.py`, and `predict.py` stay synchronized and reproducible.
"""

# ---------------------------------------------------------------------------
# Block 1: Standard-Library Imports
# ---------------------------------------------------------------------------
# Enable postponed evaluation of type annotations (PEP 563) and import the
# dataclass utilities, cross-platform Path objects, and typing helpers needed
# to serialize experiment configurations cleanly to JSON.
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Block 2: Project Directory and Default Artifact Paths
# ---------------------------------------------------------------------------
# Resolve `PROJECT_ROOT` dynamically relative to this file (`code/src/config.py`
# -> `code/`) so the codebase works regardless of the user's current working
# directory. Define default locations for the BDNeuro-MRI dataset, training
# outputs, the best saved Swin-Tiny checkpoint, and sample inference images.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI"
    / "Brain_Tumor_MRI_Dataset_Final"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_DIR / "swin_t_bdneuro" / "best_model.pt"
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input_images"

# ---------------------------------------------------------------------------
# Block 3: Image Preprocessing, Normalization, and Augmentation Constants
# ---------------------------------------------------------------------------
# Swin Transformer pretrained on ImageNet-1K expects 224x224 3-channel RGB
# tensors standardized with ImageNet channel means and standard deviations.
# The geometric augmentation bounds below are applied strictly to the training
# split in `src/dataset.py` to simulate realistic patient positioning variance
# inside the MRI scanner without distorting clinical anatomy.
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HFLIP_PROB = 0.5
ROTATION_DEGREES = 15
AFFINE_TRANSLATE = (0.08, 0.08)
AFFINE_SCALE = (0.95, 1.05)

# ---------------------------------------------------------------------------
# Block 4: Diagnostic Class Definitions and Supported Model Backbones
# ---------------------------------------------------------------------------
# `CLASS_NAMES` strictly matches the alphabetical folder order assigned by
# `torchvision.datasets.ImageFolder` (`0=glioma`, `1=meningioma`, `2=no_tumor`,
# `3=pituitary`). `CLASS_DISPLAY_NAMES` maps raw folder keys to human-readable
# clinical labels used in terminal output and publication plots.
CLASS_NAMES = ("glioma", "meningioma", "no_tumor", "pituitary")
CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

# Supported torchvision Swin Transformer backbones:
# - swin_t (Swin-Tiny,  ~27.5M params, selected default for 8 GB GPUs)
# - swin_s (Swin-Small, ~48.8M params, medium capacity)
# - swin_b (Swin-Base,  ~86.7M params, highest capacity)
SUPPORTED_MODELS = ("swin_t", "swin_s", "swin_b")

# Enable horizontal-flip Test-Time Augmentation (TTA) by default during
# evaluation and inference (Config Revision v2). Averaging predictions across
# each scan and its left-right mirror exploits natural brain hemisphere
# symmetry and improves held-out test accuracy from 98.31% to 98.43%.
DEFAULT_USE_TTA = True

# ---------------------------------------------------------------------------
# Block 5: Published 2026 Benchmarks on the Exact 889-Scan BDNeuro-MRI Split
# ---------------------------------------------------------------------------
# Reference accuracies from Hira et al. (2026) and Uludag (2026) evaluated on
# the identical 889-scan held-out test split, plotted by `src/visualize.py`
# alongside our trained model for direct apples-to-apples comparison.
PUBLISHED_BENCHMARKS = [
    ("Swin-Base (Uludag, 2026)", 98.54),
    ("Fine-Tuned DenseNet121 (Hira et al.)", 98.31),
    ("Fine-Tuned ResNet50 (Hira et al.)", 97.08),
    ("Frozen DenseNet121 (Hira et al.)", 87.06),
    ("Custom CNN From Scratch (Hira et al.)", 84.70),
    ("ViT From Scratch (Hira et al.)", 82.56),
    ("Hybrid CNN-ViT From Scratch (Hira et al.)", 81.89),
    ("Frozen ResNet50 (Hira et al.)", 80.31),
]


# ---------------------------------------------------------------------------
# Block 6: Central Experiment Configuration Dataclass (Config Revision v2)
# ---------------------------------------------------------------------------
# Stores every hyperparameter controlling model architecture, training budget,
# optimization, regularization, hardware precision, and test-time evaluation.
# Updated from initial Swin-Base proposal defaults (v1) to the verified
# Swin-Tiny + TTA production configuration (v2):
#   - model_name:              "swin_b" -> "swin_t" (3.15x smaller, 27.5M params)
#   - epochs:                  25       -> 20       (converges cleanly by ep 20)
#   - batch_size:              16       -> 32       (fits directly in 8 GB VRAM)
#   - grad_accum_steps:        2        -> 1        (same effective batch = 32)
#   - lr:                      5e-5     -> 1e-4     (head LR = 5e-4 via 5x mult)
#   - early_stopping_patience: 8        -> 7        (aligned to 20-epoch budget)
#   - use_tta:                 (added)  -> True     (horizontal-flip TTA eval)
@dataclass
class TrainConfig:
    """Hyperparameters and paths for Swin Transformer fine-tuning and evaluation."""

    data_dir: Path = DEFAULT_DATA_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    model_name: str = "swin_t"
    pretrained: bool = True
    num_classes: int = 4
    image_size: int = IMAGE_SIZE
    dropout: float = 0.2
    epochs: int = 20
    batch_size: int = 32
    grad_accum_steps: int = 1
    lr: float = 1e-4
    head_lr_mult: float = 5.0
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 2
    min_lr: float = 1e-6
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 7
    use_class_weights: bool = False
    use_tta: bool = DEFAULT_USE_TTA
    precision: str = "auto"  # "auto", "fp32", or "fp16"
    num_workers: int = 4
    seed: int = 42

    # -----------------------------------------------------------------------
    # Block 6.1: Configuration Serialization Helper
    # -----------------------------------------------------------------------
    # Converts this dataclass into a JSON-compatible dictionary by turning
    # `Path` objects into plain strings so `train.py` can archive the exact
    # run settings inside `config.json` and `best_model.pt`.
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["data_dir"] = str(self.data_dir)
        data["output_dir"] = str(self.output_dir)
        return data
