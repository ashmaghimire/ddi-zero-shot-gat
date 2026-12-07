"""Metrics for the 86-way DDI task.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def macro_auprc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Compute the AUPRC of each class and average them equally.

    Args:
        y_true (np.ndarray): True class index per pair, shape (n,).
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        num_classes (int): Size of the label space.

    Returns:
        float: Unweighted mean of the per-class average precisions, or NaN when no
            class has a positive example.
    """
    scores = []
    for c in range(num_classes):
        pos = (y_true == c)
        # A class with no positives has no defined average precision. Scoring it
        # zero would penalise the mean for a class nothing could have predicted.
        if pos.sum() == 0:
            continue
        scores.append(average_precision_score(pos.astype(int), probs[:, c]))
    return float(np.mean(scores)) if scores else float("nan")


def compute_metrics(
    y_true: np.ndarray, probs: np.ndarray, num_classes: int, prefix: str = ""
) -> Dict[str, float]:
    """Compute the metrics for one set of predictions.

    Args:
        y_true (np.ndarray): True class index per pair, shape (n,).
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        num_classes (int): Size of the label space.
        prefix (str): Prepended to every key, so validation metrics can be logged
            beside training ones as `val_macro_f1` and so on.

    Returns:
        Dict[str, float]: Metric name to value, empty when `y_true` is empty.
    """
    if len(y_true) == 0:
        return {}
    y_pred = probs.argmax(axis=1)
    # Macro averages cover only the classes present in this subset, so a stratum
    # spanning part of the label space is not penalised for types it cannot hold.
    present = np.unique(y_true)
    m = {
        "n": int(len(y_true)),
        "n_classes_present": int(len(present)),
        "accuracy": float((y_pred == y_true).mean()),
        # Unweighted mean F1: a rare type counts as much as a head one.
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_precision": precision_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_recall": recall_score(
            y_true, y_pred, labels=present, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=present, average="weighted", zero_division=0),
        "macro_auprc": macro_auprc(y_true, probs, num_classes),
    }
    return {f"{prefix}{k}": v for k, v in m.items()}


def per_class_table(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
    train_counts: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Build a per-class table of precision, recall, F1, AUPRC and support.

    Args:
        y_true (np.ndarray): True class index per pair, shape (n,).
        probs (np.ndarray): Predicted class probabilities, shape (n, num_classes).
        num_classes (int): Size of the label space.
        train_counts (Optional[np.ndarray]): Training-set count per class. When
            given, it is joined on as `train_support` for the rarity analysis.

    Returns:
        pd.DataFrame: One row per class. `n_predicted` separates a class the model
            predicts and gets wrong from one it never predicts at all.
    """
    y_pred = probs.argmax(axis=1)
    # Every class keeps a row, even one absent from this split, so tables from
    # different runs and strata stay row-aligned and joinable.
    labels = np.arange(num_classes)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    ap = []
    for c in labels:
        pos = (y_true == c)
        # NaN rather than 0, so a class that cannot be measured on this split is
        # not read as one the model failed on.
        ap.append(average_precision_score(pos.astype(int), probs[:, c]) if pos.sum() else np.nan)

    df = pd.DataFrame({
        "class": labels,
        "test_support": support,
        "precision": p,
        "recall": r,
        "f1": f1,
        "auprc": ap,
        "n_predicted": np.bincount(y_pred, minlength=num_classes),
    })
    if train_counts is not None:
        df["train_support"] = train_counts
    return df


def format_metrics(m: Dict[str, float], title: str = "") -> str:
    """Format a metrics dictionary into a table.

    Args:
        m (Dict[str, float]): Metrics as returned by `compute_metrics`.
        title (str): Optional heading placed above the table.

    Returns:
        str: Printable block listing the metrics present in `m`, in a fixed order.
    """
    keys = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_auprc", "Macro AUPRC"),
        ("weighted_f1", "Weighted F1"),
    ]
    lines = [f"  {title}" if title else ""]
    lines.append(f"    n = {m.get('n', 0):,}  ({m.get('n_classes_present', 0)} classes present)")
    for k, label in keys:
        if k in m:
            lines.append(f"    {label:<18s} {m[k]:.4f}")
    return "\n".join(x for x in lines if x)


