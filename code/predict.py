"""Run inference on one or more brain MRI images using a trained Swin checkpoint.

Provides a lightweight CLI for classifying individual MRI scans or an entire
folder of unseen images (defaulting to `code/input_images/`). Loads the saved
Swin Transformer checkpoint, applies deterministic 224x224 RGB preprocessing,
computes 4-class softmax probabilities (with optional horizontal-flip TTA
enabled by default per Config Revision v2), prints clean per-image predictions,
and optionally saves structured results to JSON.
"""

# ---------------------------------------------------------------------------
# Block 1: Imports and Supported Image Extension Whitelist
# ---------------------------------------------------------------------------
# Import CLI parsing, JSON export, PyTorch inference primitives, project
# constants, image loader/transforms, and model builder. `IMAGE_EXTENSIONS`
# restricts folder scanning strictly to valid raster medical/image formats.
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.config import (
    CLASS_DISPLAY_NAMES,
    DEFAULT_CHECKPOINT,
    DEFAULT_INPUT_DIR,
    DEFAULT_USE_TTA,
)
from src.dataset import get_transforms, rgb_pil_loader
from src.model import build_swin_classifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------------------
# Block 2: Input File and Directory Image Collector
# ---------------------------------------------------------------------------
# Accepts a mix of individual image paths and/or directory paths. Directories
# are scanned recursively in deterministic alphabetical order for files matching
# `IMAGE_EXTENSIONS`. Raises descriptive errors if a path is missing or empty.
def collect_image_paths(inputs: List[Path]) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        if item.is_dir():
            for child in sorted(item.rglob("*")):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS:
                    paths.append(child)
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f"Input path does not exist: {item}")
    if not paths:
        raise ValueError(
            "No MRI image files found. Put your .jpg/.png scan(s) inside "
            f"'{DEFAULT_INPUT_DIR.name}/' or pass image path(s) directly."
        )
    return paths


# ---------------------------------------------------------------------------
# Block 3: Core Batched-Free Single-Scan Inference Engine
# ---------------------------------------------------------------------------
# Loads the saved checkpoint once onto CUDA or CPU, rebuilds the matching Swin
# Transformer architecture, sets deterministic `.eval()` mode inside
# `@torch.no_grad()`, and predicts each image's class label, confidence score,
# and full 4-class probability distribution (with optional horizontal-flip TTA).
@torch.no_grad()
def predict_images(
    checkpoint_path: Path,
    image_paths: List[Path],
    tta: bool = DEFAULT_USE_TTA,
) -> List[Dict[str, Any]]:
    # Select GPU if available (otherwise CPU) and deserialize checkpoint metadata
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_name = checkpoint["model_name"]
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", 224))
    dropout = float(checkpoint.get("dropout", 0.2))

    # Build deterministic preprocessing transform and restore model weights
    _, eval_tf = get_transforms(image_size=image_size)
    model = build_swin_classifier(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Classify each MRI scan sequentially and store structured prediction records
    results: List[Dict[str, Any]] = []
    for img_path in image_paths:
        # Convert grayscale/RGBA/RGB scan to 3-channel RGB and normalize tensor
        img = rgb_pil_loader(str(img_path))
        tensor = eval_tf(img).unsqueeze(0).to(device)

        # Forward pass; average logits with horizontal mirror when TTA is enabled
        logits = model(tensor)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(tensor, dims=[3])))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        # Select top-1 predicted class and package all probabilities for output
        pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        pred_key = class_names[pred_idx]
        results.append(
            {
                "image": str(img_path),
                "predicted_class": pred_key,
                "predicted_label": CLASS_DISPLAY_NAMES.get(pred_key, pred_key),
                "confidence": round(float(probs[pred_idx]), 6),
                "probabilities": {
                    cls: round(float(prob), 6) for cls, prob in zip(class_names, probs)
                },
            }
        )
    return results


# ---------------------------------------------------------------------------
# Block 4: Inference Command-Line Argument Parser
# ---------------------------------------------------------------------------
# Configures optional checkpoint path, positional image/folder inputs (defaulting
# to `code/input_images/` when omitted), TTA toggle (`--tta` / `--no-tta`), and
# optional `--json-out` path for downstream reporting or clinical integration.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict brain tumor class from MRI scan(s) with a trained Swin Transformer."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=(
            "Path to trained checkpoint "
            f"(default: {DEFAULT_CHECKPOINT.relative_to(DEFAULT_INPUT_DIR.parent)})."
        ),
    )
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="*",
        help="Image file(s) or folder(s). Defaults to ./input_images/ when omitted.",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_TTA,
        help=(
            "Enable/disable horizontal-flip test-time augmentation "
            f"(default: {DEFAULT_USE_TTA})."
        ),
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save structured predictions as a JSON file.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Block 5: CLI Entry Point, Formatted Terminal Output & Optional JSON Export
# ---------------------------------------------------------------------------
# Collects target MRI files, invokes `predict_images`, formats an aligned table
# displaying filename, predicted clinical class, top confidence, and all four
# class percentages, and writes JSON output if `--json-out` was provided.
def main() -> None:
    args = parse_args()
    inputs = args.inputs if args.inputs else [DEFAULT_INPUT_DIR]
    try:
        image_paths = collect_image_paths(inputs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Notice: {exc}")
        return

    results = predict_images(args.checkpoint, image_paths, tta=args.tta)

    # Display aligned per-image diagnosis and full 4-class probability breakdown
    for res in results:
        probs_str = " | ".join(
            f"{cls}: {p * 100:5.2f}%" for cls, p in res["probabilities"].items()
        )
        print(
            f"{Path(res['image']).name:<30s} -> "
            f"{res['predicted_label']:<16s} ({res['confidence'] * 100:6.2f}%)  "
            f"[{probs_str}]"
        )

    # Optionally write machine-readable predictions JSON file
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved predictions JSON to: {args.json_out}")


# ---------------------------------------------------------------------------
# Block 6: Direct Script Execution Guard
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
