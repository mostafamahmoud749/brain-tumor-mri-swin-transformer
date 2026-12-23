"""Fine-tune a Swin Transformer on BDNeuro-MRI and evaluate on the held-out test set.

Implements the complete end-to-end deep learning pipeline:
  1. 224x224 resizing, ImageNet channel normalization, training-only augmentations
     (horizontal flips, ±15° rotations, affine shifts/scales); untouched val/test.
  2. ImageNet-pretrained Swin Transformer (`swin_t` default, plus `swin_s`/`swin_b`)
     with a regularized 4-class Dropout + Linear classification head.
  3. AdamW optimizer with differential learning rates, selective weight decay,
     2-epoch linear warmup + cosine learning-rate decay, gradient clipping, and
     label-smoothed cross-entropy loss.
  4. Best-checkpoint selection by Validation Macro-F1 (val-loss tie-breaker),
     early stopping, and final held-out test evaluation (with configurable
     horizontal-flip TTA) generating metrics, CSVs, and publication plots.
"""

# ---------------------------------------------------------------------------
# Block 1: Standard, Scientific, Deep Learning, and Project Module Imports
# ---------------------------------------------------------------------------
# Import CLI parsing, JSON serialization, timing, math, NumPy/Pandas, PyTorch
# training primitives, tqdm progress bars, and all five custom `src/` modules.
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


# ---------------------------------------------------------------------------
# Block 2: Global Deterministic Random-Seed Initializer
# ---------------------------------------------------------------------------
# Fixes pseudorandom generators across Python's `random`, NumPy, CPU PyTorch,
# and all CUDA devices so weight initialization, data shuffling, and stochastic
# augmentations remain reproducible across experiments.
def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Block 3: Hardware-Aware Numerical Precision Selector (FP32 vs. FP16 AMP)
# ---------------------------------------------------------------------------
# Automatically selects FP32 on CPU and on older Pascal GPUs (sm_60/sm_61 such
# as NVIDIA Quadro P4000, which lack Tensor Cores and run FP16 slower than
# FP32), while enabling FP16 Automatic Mixed Precision on Volta+ GPUs (sm_70+).
def resolve_precision(precision: str, device: torch.device) -> bool:
    """Decide whether to enable FP16 AMP based on device compute capability."""
    if device.type != "cuda":
        return False
    if precision == "fp16":
        return True
    if precision == "fp32":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 7


# ---------------------------------------------------------------------------
# Block 4: Step-Wise Linear Warmup + Cosine Annealing LR Scheduler
# ---------------------------------------------------------------------------
# Returns a `LambdaLR` multiplier function applied equally across all AdamW
# parameter groups (preserving the 5x head-to-backbone LR ratio):
#   - Warmup phase (`step < warmup_steps`): linearly ramps from 2% to 100% of
#     peak LR so random head gradients do not destabilize pretrained weights.
#   - Cosine decay phase: smoothly anneals LR from peak down to `min_lr`
#     following `min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * progress))`.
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


# ---------------------------------------------------------------------------
# Block 5: Single Training Epoch Loop with Gradient Accumulation & Clipping
# ---------------------------------------------------------------------------
# Iterates over every mini-batch in the training DataLoader, performs forward
# pass (with optional AMP autocast), scales loss by exact accumulation window
# size (handling trailing partial windows accurately), backpropagates gradients,
# clips global L2 gradient norm to `grad_clip_norm` to prevent attention spikes,
# updates AdamW weights, and advances the learning-rate scheduler per step.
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
    # Activate training mode (enables Dropout) and clear stale gradients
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
        # Transfer image batch and integer labels to target device (GPU/CPU)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Compute exact window size so the final partial accumulation window
        # averages gradients cleanly without under-weighting remaining batches
        window_start = (step // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)

        # Forward pass and label-smoothed cross-entropy loss calculation
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        # Backpropagate scaled loss through Swin Transformer layers
        scaled_loss = loss / float(window_size)
        if use_amp and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        # Perform optimizer update on accumulation boundary or final batch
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

        # Accumulate epoch loss and accuracy metrics for live progress readout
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


# ---------------------------------------------------------------------------
# Block 6: Validation / Held-Out Test Evaluation Loop (with Optional TTA)
# ---------------------------------------------------------------------------
# Switches the network to deterministic evaluation mode (`model.eval()` and
# `@torch.no_grad()`), runs forward inference over an entire split, optionally
# averages logits from original and horizontally flipped MRI scans (`tta=True`,
# exploiting left-right brain symmetry), converts logits to softmax
# probabilities, and returns average loss, full metrics dict, and raw arrays.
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

    # Stream batches without tracking autograd graphs to maximize speed/memory
    pbar = tqdm(loader, desc=f"[{desc}]", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Compute logits; when TTA is enabled, average original and mirrored scan
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            if tta:
                logits_flip = model(torch.flip(images, dims=[3]))
                logits = 0.5 * (logits + logits_flip)
            loss = criterion(logits, targets)

        # Convert logits to calibrated class probabilities via softmax
        probs = torch.softmax(logits.float(), dim=1)
        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    # Concatenate all batches and compute full multi-class diagnostic metrics
    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob, class_names)
    avg_loss = running_loss / max(total, 1)
    return avg_loss, metrics, y_true, y_pred, y_prob


# ---------------------------------------------------------------------------
# Block 7: Complete Evaluation Artifact & Visualization Exporter
# ---------------------------------------------------------------------------
# Persists every quantitative and visual output for a finished evaluation run:
#   - `test_metrics.json`              (machine-readable metrics + CM)
#   - `classification_report.txt`      (human-readable summary report)
#   - `confusion_matrix.csv`           (4x4 tabular confusion matrix)
#   - `test_predictions.csv`           (all 889 scan-level predictions)
#   - `misclassified_test_samples.csv` (errors sorted by highest confidence)
#   - 4 high-resolution PNG charts     (CM, ROC, error grid, benchmark bars)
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

    # Export JSON metrics dictionary and plain-text classification summary
    metrics_to_save = dict(test_metrics)
    metrics_to_save["test_loss"] = float(test_loss)
    report_text = metrics_to_save.pop("classification_report")

    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, indent=2)

    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
        f.write(
            f"\nAccuracy:        {test_metrics['accuracy'] * 100:.2f}% "
            f"({test_metrics['correct']}/{test_metrics['total']})\n"
        )
        f.write(f"Macro Precision: {test_metrics['macro_precision']:.4f}\n")
        f.write(f"Macro Recall:    {test_metrics['macro_recall']:.4f}\n")
        f.write(f"Macro F1-Score:  {test_metrics['macro_f1']:.4f}\n")
        f.write(f"Macro AUROC:     {test_metrics['macro_auroc']:.4f}\n")

    # Export confusion matrix, all predictions, and misclassified-only CSVs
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

    # Render all four diagnostic plots using pretty backbone display names
    pretty_model = {
        "swin_t": "Swin-Tiny",
        "swin_s": "Swin-Small",
        "swin_b": "Swin-Base",
    }.get(model_name, model_name)

    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        class_names=class_names,
        save_path=output_dir / "confusion_matrix.png",
        title=(
            f"4x4 Confusion Matrix — {pretty_model} on BDNeuro-MRI Test Set "
            f"(n={test_metrics['total']})"
        ),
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


# ---------------------------------------------------------------------------
# Block 8: Command-Line Interface Argument Parser (Synced to TrainConfig v2)
# ---------------------------------------------------------------------------
# Pulls every default directly from `TrainConfig()` in `src/config.py` so CLI
# flags and dataclass defaults never drift out of sync. Exposes full control
# over backbone choice, epochs, batch size, learning rates, regularization,
# precision, TTA evaluation toggle (`--tta` / `--no-tta`), and random seed.
def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Train Swin Transformer for 4-class Brain Tumor MRI Classification "
            "(BDNeuro-MRI)."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default=defaults.model_name,
        choices=list(SUPPORTED_MODELS),
        help=f"Swin Transformer backbone variant (default: {defaults.model_name}).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch without ImageNet-1K pretrained weights.",
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=defaults.grad_accum_steps,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=defaults.lr,
        help="Backbone peak learning rate.",
    )
    parser.add_argument(
        "--head-lr-mult",
        type=float,
        default=defaults.head_lr_mult,
        help="LR multiplier for the newly initialized classification head.",
    )
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument(
        "--label-smoothing", type=float, default=defaults.label_smoothing
    )
    parser.add_argument("--warmup-epochs", type=int, default=defaults.warmup_epochs)
    parser.add_argument("--min-lr", type=float, default=defaults.min_lr)
    parser.add_argument("--grad-clip", type=float, default=defaults.grad_clip_norm)
    parser.add_argument(
        "--patience",
        type=int,
        default=defaults.early_stopping_patience,
        help="Early stopping patience (epochs without val Macro-F1 gain).",
    )
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="Apply inverse-frequency class weights to training cross-entropy loss.",
    )
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=defaults.use_tta,
        help="Enable/disable horizontal-flip TTA for final held-out test evaluation.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=defaults.precision,
        choices=["auto", "fp32", "fp16"],
        help="Training precision ('auto' uses FP32 on Pascal sm_61 and FP16 AMP on Volta+).",
    )
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Block 9: Main End-to-End Fine-Tuning & Held-Out Test Pipeline
# ---------------------------------------------------------------------------
# Orchestrates the entire experiment lifecycle in six sequential phases:
#   Phase 9.1: Parse CLI arguments, build `TrainConfig`, seed RNGs & select device.
#   Phase 9.2: Load train/val/test DataLoaders and print class counts.
#   Phase 9.3: Build adapted Swin model, loss functions, AdamW, and LR schedule.
#   Phase 9.4: Save full `config.json` manifest before training begins.
#   Phase 9.5: Run epoch loop with validation, best-Macro-F1 checkpointing,
#              history logging, and early stopping.
#   Phase 9.6: Plot training curves, reload `best_model.pt`, evaluate once on
#              the untouched 889-scan held-out test set, and save all artifacts.
def main() -> None:
    # -----------------------------------------------------------------------
    # Phase 9.1: Experiment Setup, Hardware Detection, and Reproducibility
    # -----------------------------------------------------------------------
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
        use_tta=args.tta,
        precision=args.precision,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    use_amp = resolve_precision(cfg.precision, device)

    # Display hardware banner and active experiment configuration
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
    print(
        f"Backbone:    {cfg.model_name} "
        f"(pretrained={cfg.pretrained}, dropout={cfg.dropout})"
    )
    print(
        f"Batch size:  {cfg.batch_size} x {cfg.grad_accum_steps} accum "
        f"= {cfg.batch_size * cfg.grad_accum_steps} effective"
    )
    print(f"Test TTA:    {cfg.use_tta}")
    print(f"Output dir:  {run_dir}")

    # -----------------------------------------------------------------------
    # Phase 9.2: Load BDNeuro-MRI Splits and Verify Class Distribution
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Phase 9.3: Build Model, Loss Functions, AdamW Optimizer, and LR Schedule
    # -----------------------------------------------------------------------
    model = build_swin_classifier(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
        pretrained=cfg.pretrained,
    ).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"\nParameters:  {total_params:,} total | {trainable_params:,} trainable")

    # Training uses label-smoothed CE; validation/test use standard unsmoothed CE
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

    # Configure AdamW with 4 differential-LR / selective-weight-decay groups
    param_groups = build_optimizer_param_groups(
        model=model,
        lr=cfg.lr,
        head_lr_mult=cfg.head_lr_mult,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    # Configure step-wise 2-epoch linear warmup + cosine LR decay to min_lr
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

    # -----------------------------------------------------------------------
    # Phase 9.4: Archive Complete Run Metadata to `config.json`
    # -----------------------------------------------------------------------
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

    # -----------------------------------------------------------------------
    # Phase 9.5: Main Training Loop with Checkpointing & Early Stopping
    # -----------------------------------------------------------------------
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

        # Train for one full pass over the augmented 4,160-scan training split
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

        # Evaluate on the untouched 892-scan validation split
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

        # Record all epoch metrics for CSV/JSON export and learning-curve plots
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

        # Select best checkpoint by Validation Macro-F1 (lower val_loss breaks ties)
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

        # Print per-epoch training/validation status line and flush history files
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_time:5.1f}s) | "
            f"LR {current_lr:.2e} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc * 100:6.2f}% | "
            f"Val Loss {val_loss:.4f} Acc {val_metrics['accuracy'] * 100:6.2f}% "
            f"F1 {val_f1:.4f} AUROC {val_metrics['macro_auroc']:.4f}{marker}",
            flush=True,
        )

        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        with open(run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # Halt early if validation Macro-F1 plateaus for `patience` epochs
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

    # -----------------------------------------------------------------------
    # Phase 9.6: Plot Learning Curves & Run Final Held-Out Test Evaluation
    # -----------------------------------------------------------------------
    plot_training_curves(
        history=history,
        best_epoch=best_epoch,
        save_path=run_dir / "training_curves.png",
    )

    # Reload best saved checkpoint weights before touching the 889-scan test set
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
        tta=cfg.use_tta,
        desc="held-out test",
    )

    # Export all final test metrics, CSV tables, and diagnostic charts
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

    # Print final summary scorecard to the terminal
    print("\n" + "=" * 72)
    print(f"HELD-OUT TEST SET RESULTS (BDNeuro-MRI, n = 889, TTA = {cfg.use_tta})")
    print("=" * 72)
    print(
        f"Test Accuracy:   {test_metrics['accuracy'] * 100:.2f}% "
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


# ---------------------------------------------------------------------------
# Block 10: Direct Script Entry Point
# ---------------------------------------------------------------------------
# Executes `main()` only when `train.py` is run directly (not when imported by
# `evaluate.py` to reuse `evaluate_split`, `resolve_precision`, and
# `save_test_artifacts`).
if __name__ == "__main__":
    main()
