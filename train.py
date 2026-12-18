"""Fine-tune a Swin Transformer on BDNeuro-MRI and evaluate on the held-out test set.

Implements the exact pipeline from the Computer Vision Course project proposal:
  1. 224x224 resizing, ImageNet channel normalization, training-only augmentations
     (horizontal flips, mild rotations, affine shifts); untouched val/test splits.
  2. ImageNet-pretrained Swin Transformer (swin_b / swin_t / swin_s) with a 4-class
     Dropout + Linear classification head.
  3. AdamW optimizer, linear warmup + cosine learning-rate decay, label-smoothed
     cross-entropy loss.
  4. Full held-out evaluation on the 889-scan test set: accuracy, macro precision,
     macro recall, macro F1, macro AUROC, 4x4 confusion matrix, ROC curves, and
     misclassified-scan error analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    SUPPORTED_MODELS,
    TrainConfig,
)
from src.dataset import build_dataloaders, compute_class_weights, summarize_datasets
from src.metrics import (
    build_error_analysis_dataframe,
    build_predictions_dataframe,
    compute_classification_metrics,
)
from src.model import (
    build_optimizer_param_groups,
    build_swin_classifier,
    count_parameters,
)
from src.visualize import (
    plot_benchmark_comparison,
    plot_confusion_matrix,
    plot_error_analysis_grid,
    plot_roc_curves,
    plot_training_curves,
)


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_precision(precision: str, device: torch.device) -> bool:
    """Decide whether to enable FP16 AMP.

    On Pascal GPUs (sm_60/sm_61 such as Quadro P4000) there are no Tensor Cores and
    FP16 arithmetic runs far slower than FP32, so 'auto' enables AMP only for Volta+
    (compute capability >= 7.0).
    """
    if device.type != "cuda":
        return False
    if precision == "fp16":
        return True
    if precision == "fp32":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 7


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a step-wise linear warmup + cosine annealing LR schedule."""
    min_lr_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return max(0.02, float(current_step + 1) / float(warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    grad_accum_steps: int,
    grad_clip_norm: float,
    use_amp: bool,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """Run one training epoch with gradient accumulation and gradient clipping."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(loader)

    pbar = tqdm(
        enumerate(loader),
        total=num_batches,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d} [train]",
        leave=False,
    )

    for step, (images, targets) in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Compute exact window size for the last partial accumulation window
        window_start = (step // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaled_loss = loss / float(window_size)
        if use_amp and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        should_step = ((step + 1) % grad_accum_steps == 0) or (step + 1 == num_batches)
        if should_step:
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

        pbar.set_postfix(
            loss=f"{running_loss / max(total, 1):.4f}",
            acc=f"{100.0 * correct / max(total, 1):.2f}%",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
    use_amp: bool = False,
    tta: bool = False,
    desc: str = "eval",
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on a validation or test DataLoader."""
    model.eval()
    running_loss = 0.0
    total = 0

    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    pbar = tqdm(loader, desc=f"[{desc}]", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            if tta:
                logits_flip = model(torch.flip(images, dims=[3]))
                logits = 0.5 * (logits + logits_flip)
            loss = criterion(logits, targets)

        probs = torch.softmax(logits.float(), dim=1)
        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names)
    avg_loss = running_loss / max(total, 1)
    return avg_loss, metrics, y_true, y_pred, y_prob


def save_test_artifacts(
    output_dir: Path,
    model_name: str,
    test_loss: float,
    test_metrics: Dict[str, Any],
    filepaths: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    """Save metrics JSON, classification report, predictions CSV, error analysis, and plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = test_metrics["class_names"]

    metrics_to_save = dict(test_metrics)
    metrics_to_save["test_loss"] = float(test_loss)
    report_text = metrics_to_save.pop("classification_report")

    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
        f.write(
            f"\nAccuracy:        {test_metrics['accuracy']*100:.2f}% "
            f"({test_metrics['correct']}/{test_metrics['total']})\n"
        )
        f.write(f"Macro Precision: {test_metrics['macro_precision']:.4f}\n")
        f.write(f"Macro Recall:    {test_metrics['macro_recall']:.4f}\n")
        f.write(f"Macro F1-Score:  {test_metrics['macro_f1']:.4f}\n")
        f.write(f"Macro AUROC:     {test_metrics['macro_auroc']:.4f}\n")

    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=[f"true_{c}" for c in class_names],
        columns=[f"pred_{c}" for c in class_names],
    )
    cm_df.to_csv(output_dir / "confusion_matrix.csv")

    preds_df = build_predictions_dataframe(filepaths, y_true, y_pred, y_prob, class_names)
    preds_df.to_csv(output_dir / "test_predictions.csv", index=False)

    errors_df = build_error_analysis_dataframe(preds_df)
    errors_df.to_csv(output_dir / "misclassified_test_samples.csv", index=False)

    pretty_model = {
        "swin_t": "Swin-Tiny",
        "swin_s": "Swin-Small",
        "swin_b": "Swin-Base",
    }.get(model_name, model_name)

    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        class_names=class_names,
        save_path=output_dir / "confusion_matrix.png",
        title=f"4x4 Confusion Matrix — {pretty_model} on BDNeuro-MRI Test Set (n={test_metrics['total']})",
    )
    plot_roc_curves(
        y_true=y_true,
        y_prob=y_prob,
        class_names=class_names,
        save_path=output_dir / "roc_curves.png",
        macro_auroc=test_metrics["macro_auroc"],
    )
    plot_error_analysis_grid(
        errors_df=errors_df,
        save_path=output_dir / "error_analysis_grid.png",
        max_images=16,
    )
    plot_benchmark_comparison(
        test_accuracy_pct=test_metrics["accuracy"] * 100.0,
        model_label=f"Our {pretty_model} (This Project)",
        save_path=output_dir / "benchmark_comparison.png",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Swin Transformer for 4-class Brain Tumor MRI Classification (BDNeuro-MRI)."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default="swin_b",
        choices=list(SUPPORTED_MODELS),
        help="Swin Transformer backbone variant (default: swin_b).",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Train from scratch (no ImageNet weights).")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Backbone peak learning rate.")
    parser.add_argument("--head-lr-mult", type=float, default=5.0, help="LR multiplier for the new classification head.")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience (epochs).")
    parser.add_argument("--class-weights", action="store_true", help="Apply inverse-frequency class weights to loss.")
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        choices=["auto", "fp32", "fp16"],
        help="Training precision ('auto' uses FP32 on Pascal sm_61 and FP16 AMP on Volta+).",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"{args.model}_bdneuro"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        data_dir=args.data_dir,
        output_dir=run_dir,
        model_name=args.model,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        head_lr_mult=args.head_lr_mult,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        min_lr=args.min_lr,
        grad_clip_norm=args.grad_clip,
        early_stopping_patience=args.patience,
        use_class_weights=args.class_weights,
        precision=args.precision,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = resolve_precision(cfg.precision, device)

    print("=" * 72)
    print("BDNeuro-MRI Brain Tumor Classification — Swin Transformer Fine-Tuning")
    print("=" * 72)
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        cc = torch.cuda.get_device_capability(device)
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        print(f"Device:      {gpu_name} (sm_{cc[0]}{cc[1]}, {vram_gb:.1f} GB VRAM)")
    else:
        print("Device:      CPU")
    print(f"Precision:   {'FP16 AMP' if use_amp else 'FP32'}")
    print(f"Backbone:    {cfg.model_name} (pretrained={cfg.pretrained}, dropout={cfg.dropout})")
    print(
        f"Batch size:  {cfg.batch_size} x {cfg.grad_accum_steps} accum "
        f"= {cfg.batch_size * cfg.grad_accum_steps} effective"
    )
    print(f"Output dir:  {run_dir}")

    loaders, ds_dict = build_dataloaders(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    class_names = list(ds_dict["train"].classes)
    cfg.num_classes = len(class_names)

    summary = summarize_datasets(ds_dict)
    print("\nDataset summary:")
    for split, counts in summary.items():
        print(f"  {split:5s}: {counts}")

    model = build_swin_classifier(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
        pretrained=cfg.pretrained,
    ).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"\nParameters:  {total_params:,} total | {trainable_params:,} trainable")

    class_weight_tensor = (
        compute_class_weights(ds_dict["train"]).to(device)
        if cfg.use_class_weights
        else None
    )
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weight_tensor,
        label_smoothing=cfg.label_smoothing,
    )
    eval_criterion = nn.CrossEntropyLoss()

    param_groups = build_optimizer_param_groups(
        model=model,
        lr=cfg.lr,
        head_lr_mult=cfg.head_lr_mult,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(loaders["train"]) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = steps_per_epoch * cfg.warmup_epochs
    scheduler = build_warmup_cosine_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        base_lr=cfg.lr,
        min_lr=cfg.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                **cfg.to_dict(),
                "class_names": class_names,
                "dataset_summary": summary,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "use_amp": use_amp,
            },
            f,
            indent=2,
        )

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_ckpt_path = run_dir / "best_model.pt"

    print("\nStarting training...\n")
    train_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        ep_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=train_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            grad_accum_steps=cfg.grad_accum_steps,
            grad_clip_norm=cfg.grad_clip_norm,
            use_amp=use_amp,
            scaler=scaler,
            epoch=epoch,
            total_epochs=cfg.epochs,
        )

        val_loss, val_metrics, _, _, _ = evaluate_split(
            model=model,
            loader=loaders["val"],
            criterion=eval_criterion,
            device=device,
            class_names=class_names,
            use_amp=use_amp,
            desc=f"Epoch {epoch:02d} val",
        )
        ep_time = time.time() - ep_start
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_auroc": val_metrics["macro_auroc"],
            "epoch_seconds": ep_time,
        }
        history.append(row)

        val_f1 = val_metrics["macro_f1"]
        improved = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and val_loss < best_val_loss
        )

        marker = ""
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            marker = "  <-- best"
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": cfg.model_name,
                    "num_classes": cfg.num_classes,
                    "class_names": class_names,
                    "image_size": cfg.image_size,
                    "dropout": cfg.dropout,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": {
                        k: v
                        for k, v in val_metrics.items()
                        if k != "classification_report"
                    },
                    "config": cfg.to_dict(),
                },
                best_ckpt_path,
            )
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_time:5.1f}s) | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc*100:6.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_metrics['accuracy']*100:6.2f}% "
            f"F1 {val_f1:.4f} AUROC {val_metrics['macro_auroc']:.4f}{marker}",
            flush=True,
        )

        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if epochs_without_improvement >= cfg.early_stopping_patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch} "
                f"(no val macro-F1 improvement for {cfg.early_stopping_patience} epochs)."
            )
            break

    total_train_time = time.time() - train_start
    print(
        f"\nTraining finished in {total_train_time / 60.0:.2f} min. "
        f"Best validation epoch: {best_epoch} (Macro-F1 = {best_val_f1:.4f})."
    )

    plot_training_curves(
        history=history,
        best_epoch=best_epoch,
        save_path=run_dir / "training_curves.png",
    )

    # Reload best checkpoint and evaluate on the untouched held-out test set (889 scans)
    print("\nLoading best checkpoint for held-out test evaluation...")
    checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_metrics, y_true, y_pred, y_prob = evaluate_split(
        model=model,
        loader=loaders["test"],
        criterion=eval_criterion,
        device=device,
        class_names=class_names,
        use_amp=use_amp,
        desc="held-out test",
    )

    test_filepaths = [path for path, _label in ds_dict["test"].samples]
    save_test_artifacts(
        output_dir=run_dir,
        model_name=cfg.model_name,
        test_loss=test_loss,
        test_metrics=test_metrics,
        filepaths=test_filepaths,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )

    print("\n" + "=" * 72)
    print("HELD-OUT TEST SET RESULTS (BDNeuro-MRI, n = 889)")
    print("=" * 72)
    print(
        f"Test Accuracy:   {test_metrics['accuracy']*100:.2f}% "
        f"({test_metrics['correct']}/{test_metrics['total']})"
    )
    print(f"Macro Precision: {test_metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {test_metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score:  {test_metrics['macro_f1']:.4f}")
    print(f"Macro AUROC:     {test_metrics['macro_auroc']:.4f}")
    print(f"Test Loss:       {test_loss:.4f}")
    print("\nPer-class classification report:")
    print(test_metrics["classification_report"])
    print(f"All artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
