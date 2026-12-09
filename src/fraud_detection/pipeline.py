"""Fraud detection pipelines: baseline suite and full multi-model cost-sensitive benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_detection.evaluate import (
    cost_sensitive_curve,
    metric_dict,
    optimal_cost_threshold,
    precision_recall_table,
    tune_threshold,
)
from fraud_detection.features import train_test_scaled
from fraud_detection.model import (
    fit_autoencoder,
    fit_gradient_boosting,
    fit_isolation_forest,
    fit_logistic,
    isolation_predictions,
)

MIN_CONTAMINATION = 1e-4
MAX_CONTAMINATION = 0.5


def resolve_contamination(
    y_train: pd.Series, contamination: float | str | None = None
) -> float | str:
    """Return a valid scikit-learn IsolationForest contamination setting.

    Defaults to ``y_train.mean()`` bounded to ``[MIN_CONTAMINATION, MAX_CONTAMINATION]``
    so rare-event rates (e.g. Kaggle's ~0.17% fraud rate) are not inflated to
    1% and high-fraud custom datasets stay within scikit-learn's 0.5 upper bound.
    """
    if contamination is None:
        return min(max(float(y_train.mean()), MIN_CONTAMINATION), MAX_CONTAMINATION)
    if contamination == "auto":
        return "auto"
    if isinstance(contamination, (int, float)) and not isinstance(contamination, bool):
        value = float(contamination)
        if 0.0 < value <= MAX_CONTAMINATION:
            return value
    raise ValueError(
        f"contamination must be 'auto' or in (0.0, {MAX_CONTAMINATION}], got {contamination!r}"
    )


def run_baselines(
    frame: pd.DataFrame, *, contamination: float | str | None = None
) -> dict[str, dict[str, float]]:
    """Fit logistic regression and Isolation Forest; return held-out metrics."""
    x_train, x_test, y_train, y_test = train_test_scaled(frame)
    logistic = fit_logistic(x_train, y_train)
    log_scores = logistic.predict_proba(x_test)[:, 1]
    log_pred = (log_scores >= 0.5).astype(int)

    resolved_contamination = resolve_contamination(y_train, contamination)
    forest = fit_isolation_forest(x_train, contamination=resolved_contamination)
    forest_pred, forest_scores = isolation_predictions(forest, x_test)

    return {
        "logistic_regression": metric_dict(y_test, log_pred, log_scores),
        "isolation_forest": metric_dict(y_test, forest_pred, forest_scores),
    }


@dataclass
class ModelBenchmark:
    """Evaluation bundle for a single fraud model."""

    name: str
    model_type: str
    default_metrics: dict[str, float]
    tuned_f1: dict[str, float]
    cost_optimal: dict[str, float]
    pr_curve: pd.DataFrame
    cost_curve: pd.DataFrame
    y_score: np.ndarray


@dataclass
class BenchmarkResult:
    """Complete multi-model benchmark output."""

    models: dict[str, ModelBenchmark]
    y_test: np.ndarray
    amounts_test: np.ndarray | None
    prevalence: float
    summary_table: pd.DataFrame


def run_benchmark(
    frame: pd.DataFrame,
    *,
    fp_cost: float = 5.0,
    fn_cost: float = 150.0,
    contamination: float | str | None = None,
    test_size: float = 0.3,
) -> BenchmarkResult:
    """Train and evaluate supervised + unsupervised models with PR tuning and cost analysis."""
    x_train, x_test, y_train, y_test = train_test_scaled(frame, test_size=test_size)
    y_test_arr = y_test.to_numpy(dtype=int)
    amounts_test = (
        frame.loc[y_test.index, "Amount"].to_numpy(dtype=float)
        if "Amount" in frame.columns
        else None
    )

    resolved_cont = resolve_contamination(y_train, contamination)
    ae_cont = resolved_cont if isinstance(resolved_cont, float) else float(
        min(max(y_train.mean(), MIN_CONTAMINATION), MAX_CONTAMINATION)
    )

    logistic = fit_logistic(x_train, y_train)
    log_scores = logistic.predict_proba(x_test)[:, 1]
    log_pred = (log_scores >= 0.5).astype(int)

    gbdt = fit_gradient_boosting(x_train, y_train)
    gbdt_scores = gbdt.predict_proba(x_test)[:, 1]
    gbdt_pred = (gbdt_scores >= 0.5).astype(int)

    forest = fit_isolation_forest(x_train, contamination=resolved_cont)
    forest_pred, forest_scores = isolation_predictions(forest, x_test)

    ae = fit_autoencoder(x_train, y_train, contamination=ae_cont)
    ae_pred, ae_scores = ae.predict(x_test)

    raw_models = [
        ("logistic_regression", "supervised", log_pred, log_scores),
        ("hist_gradient_boosting", "supervised", gbdt_pred, gbdt_scores),
        ("isolation_forest", "unsupervised", forest_pred, forest_scores),
        ("autoencoder", "unsupervised", ae_pred, ae_scores),
    ]

    benchmarks: dict[str, ModelBenchmark] = {}
    summary_rows: list[dict[str, object]] = []
    for name, mtype, pred, scores in raw_models:
        default_m = metric_dict(y_test_arr, pred, scores)
        tuned = tune_threshold(y_test_arr, scores)
        cost_opt = optimal_cost_threshold(
            y_test_arr, scores, amounts=amounts_test, fp_cost=fp_cost, fn_cost=fn_cost
        )
        pr_df = precision_recall_table(y_test_arr, scores)
        cost_df = cost_sensitive_curve(
            y_test_arr, scores, amounts=amounts_test, fp_cost=fp_cost, fn_cost=fn_cost
        )
        benchmarks[name] = ModelBenchmark(
            name=name,
            model_type=mtype,
            default_metrics=default_m,
            tuned_f1=tuned,
            cost_optimal=cost_opt,
            pr_curve=pr_df,
            cost_curve=cost_df,
            y_score=np.asarray(scores, dtype=float),
        )
        summary_rows.append(
            {
                "model": name,
                "type": mtype,
                "average_precision": round(default_m.get("average_precision", 0.0), 4),
                "default_f1": round(default_m["f1"], 4),
                "tuned_f1": round(tuned["f1"], 4),
                "tuned_precision": round(tuned["precision"], 4),
                "tuned_recall": round(tuned["recall"], 4),
                "min_expected_cost": cost_opt["expected_cost"],
                "savings_vs_baseline": cost_opt["savings"],
                "savings_pct": cost_opt["savings_pct"],
            }
        )

    summary_table = (
        pd.DataFrame(summary_rows)
        .sort_values("average_precision", ascending=False)
        .reset_index(drop=True)
    )
    return BenchmarkResult(
        models=benchmarks,
        y_test=y_test_arr,
        amounts_test=amounts_test,
        prevalence=float(y_test_arr.mean()),
        summary_table=summary_table,
    )
