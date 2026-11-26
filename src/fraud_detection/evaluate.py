"""Precision, recall, F1, and average precision helpers."""

from __future__ import annotations

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def metric_dict(y_true, y_pred, y_score=None) -> dict[str, float]:
    """Compute the headline classification metrics for an imbalanced label."""
    result = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        result["average_precision"] = float(average_precision_score(y_true, y_score))
    return result


def report(y_true, y_pred) -> str:
    """Return a text classification report with a fraud-positive focus."""
    return classification_report(y_true, y_pred, digits=3, zero_division=0)
