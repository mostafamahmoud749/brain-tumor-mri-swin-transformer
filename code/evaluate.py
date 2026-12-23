"""Standalone evaluation and error analysis script for a trained Swin checkpoint.

Loads any saved `best_model.pt` checkpoint without retraining, verifies class
alignment against the target BDNeuro-MRI split (`train`, `val`, or `test`),
runs deterministic evaluation (with configurable horizontal-flip TTA defaulting
to `DEFAULT_USE_TTA = True`), and exports metrics JSON, classification report,
per-scan prediction CSVs, misclassified-scan tables, and all diagnostic charts.
"""

# ---------------------------------------------------------------------------
# Block 1: Imports and Reusable Pipeline Helpers
# ---------------------------------------------------------------------------
# Reuses configuration defaults from `src/config.py`, deterministic evaluation
# transforms from `src/dataset.py`, model builder from `src/model.py`, and the
# core evaluation/artifact-saving routines from `train.py` to avoid code drift.
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEFAULT_CHECKPOINT, DEFAULT_DATA_DIR, DEFAULT_USE_TTA
from src.dataset import get_transforms, load_split_dataset
from src.model import build_swin_classifier
from train import evaluate_split, resolve_precision, save_test_artifacts


# ---------------------------------------------------------------------------
# Block 2: Command-Line Argument Parser
# ---------------------------------------------------------------------------
# Defines CLI options for checkpoint path, dataset location, split selection
# (`train` / `val` / `test`), batch size, worker count, TTA toggle (`--tta` or
# `--no-tta`), precision mode, and custom output directory.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Swin Transformer checkpoint on BDNeuro-MRI."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=(
            "Path to best_model.pt checkpoint "
            "(defaults to outputs/swin_t_bdneuro/best_model.pt)."
        ),
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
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
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp32", "fp16"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write metrics and plots (defaults to checkpoint parent).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Block 3: Main Standalone Checkpoint Evaluation Workflow
# ---------------------------------------------------------------------------
# Executes four steps cleanly:
#   3.1 Detect GPU/CPU device, resolve precision, and load checkpoint metadata.
#   3.2 Load target split with deterministic `eval_tf` and validate class order.
#   3.3 Reconstruct the exact Swin architecture and load trained weights.
#   3.4 Run `evaluate_split`, save all CSV/JSON/PNG artifacts, and print summary.
def main() -> None:
    # Step 3.1: Parse CLI arguments, choose device, and read checkpoint metadata
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = resolve_precision(args.precision, device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", 224))
    dropout = float(checkpoint.get("dropout", 0.2))

    # Step 3.2: Build clean evaluation DataLoader and verify class label alignment
    _, eval_tf = get_transforms(image_size=image_size)
    dataset = load_split_dataset(args.data_dir, args.split, eval_tf)
    if list(dataset.classes) != class_names:
        raise ValueError(
            f"Dataset classes {dataset.classes} do not match checkpoint classes {class_names}"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # Step 3.3: Rebuild Swin backbone (`pretrained=False` since weights come from ckpt)
    model = build_swin_classifier(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Step 3.4: Run full evaluation pass and archive metrics, CSVs, and charts
    criterion = nn.CrossEntropyLoss()
    loss, metrics, y_true, y_pred, y_prob = evaluate_split(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        class_names=class_names,
        use_amp=use_amp,
        tta=args.tta,
        desc=f"{args.split} eval",
    )

    out_dir = args.output_dir or (
        args.checkpoint.parent / f"eval_{args.split}{'_tta' if args.tta else ''}"
    )
    filepaths = [path for path, _label in dataset.samples]
    save_test_artifacts(
        output_dir=out_dir,
        model_name=model_name,
        test_loss=loss,
        test_metrics=metrics,
        filepaths=filepaths,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )

    # Print concise quantitative scorecard and full per-class report
    print(f"Checkpoint:      {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")
    print(f"Split:           {args.split} (n = {metrics['total']}, TTA = {args.tta})")
    print(
        f"Accuracy:        {metrics['accuracy'] * 100:.2f}% "
        f"({metrics['correct']}/{metrics['total']})"
    )
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score:  {metrics['macro_f1']:.4f}")
    print(f"Macro AUROC:     {metrics['macro_auroc']:.4f}")
    print(f"Loss:            {loss:.4f}\n")
    print(metrics["classification_report"])
    print(f"Saved evaluation artifacts to: {out_dir}")


# ---------------------------------------------------------------------------
# Block 4: Script Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
