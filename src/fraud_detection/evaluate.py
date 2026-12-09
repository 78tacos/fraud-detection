"""Precision-recall metrics, threshold tuning, and cost-sensitive evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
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
        y_arr = np.asarray(y_true, dtype=int)
        if len(np.unique(y_arr)) > 1:
            result["roc_auc"] = float(roc_auc_score(y_arr, y_score))
    return result


def report(y_true, y_pred) -> str:
    """Return a text classification report with a fraud-positive focus."""
    return classification_report(y_true, y_pred, digits=3, zero_division=0)


def precision_recall_table(y_true, y_score) -> pd.DataFrame:
    """Return a DataFrame of threshold, precision, recall, and F1 along the PR curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision and recall have length len(thresholds) + 1; align to thresholds.
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1 = np.divide(2.0 * p * r, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    return pd.DataFrame(
        {
            "threshold": thresholds.astype(float),
            "precision": p.astype(float),
            "recall": r.astype(float),
            "f1": f1.astype(float),
        }
    )


def tune_threshold(
    y_true,
    y_score,
    *,
    min_precision: float | None = None,
    min_recall: float | None = None,
) -> dict[str, float]:
    """Select the score threshold maximizing F1 (optionally constrained by precision/recall)."""
    pr = precision_recall_table(y_true, y_score)
    if pr.empty:
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    candidates = pr.copy()
    if min_precision is not None:
        filtered = candidates[candidates["precision"] >= min_precision]
        if not filtered.empty:
            candidates = filtered
    if min_recall is not None:
        filtered = candidates[candidates["recall"] >= min_recall]
        if not filtered.empty:
            candidates = filtered

    best = candidates.sort_values(["f1", "recall", "precision"], ascending=False).iloc[0]
    return {
        "threshold": float(best["threshold"]),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
    }


def cost_sensitive_curve(
    y_true,
    y_score,
    *,
    amounts=None,
    fp_cost: float = 5.0,
    fn_cost: float = 150.0,
    n_grid: int = 80,
) -> pd.DataFrame:
    """Evaluate expected dollar loss across decision thresholds.

    - Each false positive incurs ``fp_cost`` (manual review / customer friction).
    - Each false negative incurs its transaction ``amount`` when ``amounts`` is
      provided, or fixed ``fn_cost`` otherwise.
    """
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_score, dtype=float)
    amt_arr = (
        np.abs(np.asarray(amounts, dtype=float))
        if amounts is not None
        else np.full_like(y_arr, float(fn_cost), dtype=float)
    )

    quantiles = np.linspace(0.0, 1.0, max(10, n_grid))
    thresholds = np.unique(np.quantile(s_arr, quantiles))
    n_tx = max(len(y_arr), 1)

    rows: list[dict[str, float | int]] = []
    for thr in thresholds:
        pred = (s_arr >= thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_arr == 1)))
        fp = int(np.sum((pred == 1) & (y_arr == 0)))
        fn = int(np.sum((pred == 0) & (y_arr == 1)))
        tn = int(np.sum((pred == 0) & (y_arr == 0)))
        fn_loss = float(np.sum(amt_arr[(pred == 0) & (y_arr == 1)]))
        fp_loss = float(fp * fp_cost)
        total_cost = fn_loss + fp_loss
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "threshold": float(thr),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": prec,
                "recall": rec,
                "fp_loss": round(fp_loss, 2),
                "fn_loss": round(fn_loss, 2),
                "expected_cost": round(total_cost, 2),
                "cost_per_tx": round(total_cost / n_tx, 4),
            }
        )
    return pd.DataFrame(rows)


def optimal_cost_threshold(
    y_true,
    y_score,
    *,
    amounts=None,
    fp_cost: float = 5.0,
    fn_cost: float = 150.0,
) -> dict[str, float]:
    """Return the threshold minimizing expected dollar loss and savings vs no-model baseline."""
    y_arr = np.asarray(y_true, dtype=int)
    amt_arr = (
        np.abs(np.asarray(amounts, dtype=float))
        if amounts is not None
        else np.full_like(y_arr, float(fn_cost), dtype=float)
    )
    baseline_cost = float(np.sum(amt_arr[y_arr == 1]))
    curve = cost_sensitive_curve(
        y_arr, y_score, amounts=amounts, fp_cost=fp_cost, fn_cost=fn_cost
    )
    best = curve.sort_values("expected_cost", ascending=True).iloc[0]
    min_cost = float(best["expected_cost"])
    savings = baseline_cost - min_cost
    savings_pct = (savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0
    return {
        "threshold": float(best["threshold"]),
        "expected_cost": min_cost,
        "baseline_cost": round(baseline_cost, 2),
        "savings": round(savings, 2),
        "savings_pct": round(savings_pct, 2),
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "fp": float(best["fp"]),
        "fn": float(best["fn"]),
    }
