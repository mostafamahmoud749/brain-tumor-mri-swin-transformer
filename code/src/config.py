"""Configuration and constants for BDNeuro-MRI Swin Transformer classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI"
    / "Brain_Tumor_MRI_Dataset_Final"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_DIR / "swin_t_bdneuro" / "best_model.pt"
DEFAULT_INPUT_DIR = PROJECT_ROOT / "input_images"

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Alphabetical order matching torchvision.datasets.ImageFolder
CLASS_NAMES = ("glioma", "meningioma", "no_tumor", "pituitary")
CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

SUPPORTED_MODELS = ("swin_t", "swin_s", "swin_b")

# Published 2026 benchmarks on the exact 889-scan BDNeuro-MRI test split (from proposal)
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


@dataclass
class TrainConfig:
    """Hyperparameters and paths for Swin Transformer fine-tuning."""

    data_dir: Path = DEFAULT_DATA_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    model_name: str = "swin_b"
    pretrained: bool = True
    num_classes: int = 4
    image_size: int = IMAGE_SIZE
    dropout: float = 0.2
    epochs: int = 25
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 5e-5
    head_lr_mult: float = 5.0
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    warmup_epochs: int = 2
    min_lr: float = 1e-6
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    use_class_weights: bool = False
    precision: str = "auto"  # "auto", "fp32", or "fp16"
    num_workers: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["data_dir"] = str(self.data_dir)
        data["output_dir"] = str(self.output_dir)
        return data
