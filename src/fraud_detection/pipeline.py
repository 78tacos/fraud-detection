"""Train both baseline models on a frame and return evaluation metrics."""

from __future__ import annotations

import pandas as pd

from fraud_detection.evaluate import metric_dict
from fraud_detection.features import train_test_scaled
from fraud_detection.model import fit_isolation_forest, fit_logistic, isolation_predictions


def run_baselines(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit logistic regression and Isolation Forest; return held-out metrics."""
    x_train, x_test, y_train, y_test = train_test_scaled(frame)
    logistic = fit_logistic(x_train, y_train)
    log_scores = logistic.predict_proba(x_test)[:, 1]
    log_pred = (log_scores >= 0.5).astype(int)

    contamination = max(float(y_train.mean()), 0.01)
    forest = fit_isolation_forest(x_train, contamination=contamination)
    forest_pred, forest_scores = isolation_predictions(forest, x_test)

    return {
        "logistic_regression": metric_dict(y_test, log_pred, log_scores),
        "isolation_forest": metric_dict(y_test, forest_pred, forest_scores),
    }
