"""Standalone evaluation and error analysis script for a trained Swin checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEFAULT_CHECKPOINT, DEFAULT_DATA_DIR
from src.dataset import get_transforms, load_split_dataset
from src.model import build_swin_classifier
from train import evaluate_split, resolve_precision, save_test_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained Swin Transformer checkpoint on BDNeuro-MRI."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to best_model.pt checkpoint (defaults to outputs/swin_t_bdneuro/best_model.pt).",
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
        action="store_true",
        help="Enable horizontal-flip test-time augmentation.",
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


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = resolve_precision(args.precision, device)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", 224))
    dropout = float(checkpoint.get("dropout", 0.2))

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

    model = build_swin_classifier(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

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

    out_dir = args.output_dir or (args.checkpoint.parent / f"eval_{args.split}{'_tta' if args.tta else ''}")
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

    print(f"Checkpoint:      {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")
    print(f"Split:           {args.split} (n = {metrics['total']}, TTA = {args.tta})")
    print(f"Accuracy:        {metrics['accuracy']*100:.2f}% ({metrics['correct']}/{metrics['total']})")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score:  {metrics['macro_f1']:.4f}")
    print(f"Macro AUROC:     {metrics['macro_auroc']:.4f}")
    print(f"Loss:            {loss:.4f}\n")
    print(metrics["classification_report"])
    print(f"Saved evaluation artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
