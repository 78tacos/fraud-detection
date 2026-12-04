"""Model stubs: Isolation Forest (unsupervised) and logistic regression."""

from __future__ import annotations

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression


def fit_logistic(x_train, y_train) -> LogisticRegression:
    """Fit a balanced logistic regression baseline."""
    model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=7)
    model.fit(x_train, y_train)
    return model


def fit_isolation_forest(x_train, *, contamination: float | str = 0.025) -> IsolationForest:
    """Fit an Isolation Forest anomaly detector on the training features."""
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=7,
    )
    model.fit(x_train)
    return model


def isolation_predictions(model: IsolationForest, features) -> tuple:
    """Return (labels, anomaly scores) with 1 = predicted fraud."""
    raw = model.predict(features)
    labels = (raw == -1).astype(int)
    scores = -model.decision_function(features)
    return labels, scores
