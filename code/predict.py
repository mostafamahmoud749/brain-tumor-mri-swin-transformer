"""Run inference on one or more brain MRI images using a trained Swin checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.config import CLASS_DISPLAY_NAMES, DEFAULT_CHECKPOINT, DEFAULT_INPUT_DIR
from src.dataset import get_transforms, rgb_pil_loader
from src.model import build_swin_classifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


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


@torch.no_grad()
def predict_images(
    checkpoint_path: Path,
    image_paths: List[Path],
    tta: bool = False,
) -> List[Dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_name = checkpoint["model_name"]
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", 224))
    dropout = float(checkpoint.get("dropout", 0.2))

    _, eval_tf = get_transforms(image_size=image_size)
    model = build_swin_classifier(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    results: List[Dict[str, Any]] = []
    for img_path in image_paths:
        img = rgb_pil_loader(str(img_path))
        tensor = eval_tf(img).unsqueeze(0).to(device)
        logits = model(tensor)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(tensor, dims=[3])))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict brain tumor class from MRI scan(s) with a trained Swin Transformer."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"Path to trained checkpoint (default: {DEFAULT_CHECKPOINT.relative_to(DEFAULT_INPUT_DIR.parent)}).",
    )
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="*",
        help="Image file(s) or folder(s). Defaults to ./input_images/ when omitted.",
    )
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs = args.inputs if args.inputs else [DEFAULT_INPUT_DIR]
    try:
        image_paths = collect_image_paths(inputs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Notice: {exc}")
        return
    results = predict_images(args.checkpoint, image_paths, tta=args.tta)

    for res in results:
        probs_str = " | ".join(
            f"{cls}: {p*100:5.2f}%" for cls, p in res["probabilities"].items()
        )
        print(
            f"{Path(res['image']).name:<30s} -> "
            f"{res['predicted_label']:<16s} ({res['confidence']*100:6.2f}%)  [{probs_str}]"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved predictions JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
