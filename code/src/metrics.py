"""Evaluation metrics and error analysis helpers for multi-class MRI classification.

This module computes all clinical diagnostic metrics required for imbalanced
4-class brain tumor evaluation—overall accuracy, macro and weighted Precision,
Recall, F1-Score, One-vs-Rest AUROC, per-class metrics, and the 4x4 confusion
matrix—and constructs per-image prediction and misclassified-scan audit tables.
"""

# ---------------------------------------------------------------------------
# Block 1: Imports for Numerical Arrays, DataFrames, and Scikit-Learn Metrics
# ---------------------------------------------------------------------------
# Import Path utilities, NumPy/Pandas for tabular audit outputs, and standard
# scikit-learn multi-class classification metric implementations.
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Block 2: Comprehensive Multi-Class Classification Metric Calculator
# ---------------------------------------------------------------------------
# Given ground-truth labels (`y_true`), argmax predictions (`y_pred`), softmax
# probability matrix (`y_prob`, shape [N, 4]), and class names, computes:
#   - Exact accuracy and correct/total counts
#   - Macro-averaged and support-weighted Precision, Recall, and F1-Score
#   - Per-class Precision, Recall, F1, Support, and binary One-vs-Rest AUROC
#   - Macro and weighted multi-class One-vs-Rest AUROC
#   - 4x4 confusion matrix and formatted text classification report
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute comprehensive multi-class medical classification metrics.

    Includes accuracy (plus exact count), macro/weighted precision, recall, F1-score,
    macro/weighted one-vs-rest AUROC, per-class metrics, and a 4x4 confusion matrix.
    """
    # Standardize input arrays to consistent integer and float64 dtypes
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    labels = list(range(len(class_names)))

    # Compute overall accuracy and exact hit count across the evaluated split
    total = int(len(y_true))
    correct = int(np.sum(y_true == y_pred))
    accuracy = float(accuracy_score(y_true, y_pred))

    # Compute macro (equal weight per class), weighted (support-weighted), and
    # individual per-class precision, recall, F1-score, and sample counts
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p_raw, per_r_raw, per_f1_raw, per_sup_raw = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_p = np.atleast_1d(per_p_raw)
    per_r = np.atleast_1d(per_r_raw)
    per_f1 = np.atleast_1d(per_f1_raw)
    per_sup = (
        np.atleast_1d(per_sup_raw)
        if per_sup_raw is not None
        else np.zeros(len(labels), dtype=np.int64)
    )

    # Compute multi-class One-vs-Rest (OvR) AUROC; guard with try/except in
    # case a small custom split is missing one of the classes
    try:
        macro_auroc = float(
            roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro", labels=labels
            )
        )
        weighted_auroc = float(
            roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="weighted", labels=labels
            )
        )
    except ValueError:
        macro_auroc = float("nan")
        weighted_auroc = float("nan")

    # Assemble a per-class dictionary combining precision, recall, F1, OvR
    # AUROC, and support count for each of the four MRI categories
    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls_name in enumerate(class_names):
        binary_true = (y_true == idx).astype(np.int64)
        try:
            cls_auroc = float(roc_auc_score(binary_true, y_prob[:, idx]))
        except ValueError:
            cls_auroc = float("nan")
        per_class[cls_name] = {
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1": float(per_f1[idx]),
            "auroc": cls_auroc,
            "support": int(per_sup[idx]),
        }

    # Build the 4x4 confusion matrix and human-readable text summary report
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    # Package all computed metrics into a single JSON-serializable dictionary
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "macro_auroc": macro_auroc,
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "weighted_auroc": weighted_auroc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
        "classification_report": report_text,
    }


# ---------------------------------------------------------------------------
# Block 3: Per-Sample Prediction Audit Table Builder
# ---------------------------------------------------------------------------
# Constructs a Pandas DataFrame with one row per evaluated MRI scan, recording
# its filename, path, true label, predicted label, correctness flag, top
# predicted probability (`confidence`), probability assigned to the true class,
# and all four individual class probabilities for full auditability.
def build_predictions_dataframe(
    filepaths: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Create a per-sample prediction DataFrame for full auditability and error analysis."""
    rows = []
    for path_str, t_idx, p_idx, probs in zip(filepaths, y_true, y_pred, y_prob):
        row: Dict[str, Any] = {
            "filename": Path(path_str).name,
            "filepath": str(path_str),
            "true_label": class_names[int(t_idx)],
            "pred_label": class_names[int(p_idx)],
            "correct": bool(int(t_idx) == int(p_idx)),
            "confidence": float(probs[int(p_idx)]),
            "true_class_prob": float(probs[int(t_idx)]),
        }
        # Attach individual softmax probability columns (e.g., prob_glioma)
        for cls_idx, cls_name in enumerate(class_names):
            row[f"prob_{cls_name}"] = float(probs[cls_idx])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Block 4: Misclassified-Scan Error Analysis Filter
# ---------------------------------------------------------------------------
# Filters the per-sample prediction DataFrame down to incorrect predictions and
# sorts them by descending confidence so the most confident failure modes are
# surfaced first for clinical inspection and plotted in `error_analysis_grid.png`.
def build_error_analysis_dataframe(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Filter misclassified scans sorted by highest model confidence first."""
    errors = predictions_df[~predictions_df["correct"]].copy()
    errors.sort_values(by="confidence", ascending=False, inplace=True)
    errors.reset_index(drop=True, inplace=True)
    return errors
