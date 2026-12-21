"""Publication-quality visualizations for training, evaluation, and error analysis."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import auc, roc_curve

from src.config import CLASS_DISPLAY_NAMES, PUBLISHED_BENCHMARKS


def _display_name(cls_name: str) -> str:
    return CLASS_DISPLAY_NAMES.get(cls_name, cls_name.replace("_", " ").title())


def plot_training_curves(
    history: List[Dict[str, Any]],
    best_epoch: int,
    save_path: Path,
) -> None:
    """Plot training/validation loss, accuracy, and macro-F1 curves across epochs."""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100.0 for row in history]
    val_acc = [row["val_acc"] * 100.0 for row in history]
    val_f1 = [row["val_macro_f1"] * 100.0 for row in history]
    val_auroc = [row["val_macro_auroc"] * 100.0 for row in history]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Loss
    axes[0].plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", markersize=4, label="Val Loss")
    axes[0].axvline(best_epoch, color="#0f766e", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Panel 2: Accuracy
    axes[1].plot(epochs, train_acc, marker="o", markersize=4, label="Train Accuracy")
    axes[1].plot(epochs, val_acc, marker="s", markersize=4, label="Val Accuracy")
    axes[1].axvline(best_epoch, color="#0f766e", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Classification Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(max(0.0, min(min(train_acc), min(val_acc)) - 3.0), 100.5)
    axes[1].legend()

    # Panel 3: Validation Macro-F1 & AUROC
    axes[2].plot(epochs, val_f1, marker="s", markersize=4, color="#0f766e", label="Val Macro-F1 (%)")
    axes[2].plot(epochs, val_auroc, marker="^", markersize=4, color="#2563eb", label="Val Macro-AUROC (%)")
    axes[2].axvline(best_epoch, color="#0f766e", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[2].set_title("Validation Macro-F1 & AUROC", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score (%)")
    axes[2].set_ylim(max(0.0, min(val_f1) - 3.0), 100.5)
    axes[2].legend()

    fig.suptitle("Swin Transformer Fine-Tuning Progress on BDNeuro-MRI", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
    title: str = "4x4 Confusion Matrix — BDNeuro-MRI Test Set (n=889)",
) -> None:
    """Plot a 4x4 confusion matrix displaying both raw counts and row-normalized percentages."""
    cm = np.asarray(cm, dtype=np.int64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums * 100.0

    display_labels = [_display_name(c) for c in class_names]
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1f}%)"

    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar_kws={"label": "Recall / Row Percentage (%)", "shrink": 0.88},
        linewidths=0.8,
        linecolor="white",
        square=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    plt.yticks(rotation=0)
    plt.xticks(rotation=15, ha="right")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
    macro_auroc: float,
) -> None:
    """Plot One-vs-Rest ROC curves for all four brain tumor categories."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    colors = ["#0f766e", "#2563eb", "#d97706", "#dc2626"]

    for idx, cls_name in enumerate(class_names):
        binary_true = (y_true == idx).astype(np.int64)
        fpr, tpr, _ = roc_curve(binary_true, y_prob[:, idx])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{_display_name(cls_name)} (AUROC = {roc_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Chance (0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Multi-Class ROC Curves (Macro-AUROC = {macro_auroc:.4f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_error_analysis_grid(
    errors_df: pd.DataFrame,
    save_path: Path,
    max_images: int = 16,
) -> None:
    """Render a visual grid of misclassified held-out test MRI scans for error analysis."""
    n_errors = len(errors_df)
    if n_errors == 0:
        return

    subset = errors_df.head(max_images)
    n_show = len(subset)
    cols = min(4, n_show)
    rows = math.ceil(n_show / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_idx, ax in enumerate(axes_arr):
        if ax_idx >= n_show:
            ax.axis("off")
            continue
        row = subset.iloc[ax_idx]
        with Image.open(str(row["filepath"])) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"True: {_display_name(str(row['true_label']))}\n"
            f"Pred: {_display_name(str(row['pred_label']))} ({float(row['confidence'])*100:.1f}%)\n"
            f"{row['filename']}",
            fontsize=8.5,
            color="#991b1b",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Error Analysis — Misclassified Held-Out Test Scans (Showing {n_show} of {n_errors})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_comparison(
    test_accuracy_pct: float,
    model_label: str,
    save_path: Path,
) -> None:
    """Compare our trained Swin Transformer against published 2026 BDNeuro-MRI benchmarks."""
    entries = list(PUBLISHED_BENCHMARKS) + [(model_label, test_accuracy_pct)]
    entries.sort(key=lambda item: item[1], reverse=False)

    labels = [e[0] for e in entries]
    scores = [e[1] for e in entries]
    colors = [
        "#0f766e" if lbl == model_label else ("#1d4ed8" if "Swin" in lbl else "#94a3b8")
        for lbl in labels
    ]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.barh(labels, scores, color=colors, height=0.62)
    ax.set_xlim(70, 102)
    ax.set_xlabel("Held-Out Test Accuracy (%) on BDNeuro-MRI (889 Test Scans)", fontweight="bold")
    ax.set_title("BDNeuro-MRI Classification Benchmark Comparison", fontsize=12, fontweight="bold")

    for bar, score in zip(bars, scores):
        ax.text(
            score + 0.35,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.2f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
