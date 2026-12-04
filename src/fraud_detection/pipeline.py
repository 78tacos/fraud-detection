"""Train both baseline models on a frame and return evaluation metrics."""

from __future__ import annotations

import pandas as pd

from fraud_detection.evaluate import metric_dict
from fraud_detection.features import train_test_scaled
from fraud_detection.model import fit_isolation_forest, fit_logistic, isolation_predictions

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
