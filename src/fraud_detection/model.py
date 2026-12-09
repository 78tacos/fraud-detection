"""Fraud detection models: supervised (Logistic, Gradient Boosting) and anomaly detectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor


def fit_logistic(x_train, y_train) -> LogisticRegression:
    """Fit a balanced logistic regression baseline."""
    model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=7)
    model.fit(x_train, y_train)
    return model


def fit_gradient_boosting(x_train, y_train) -> HistGradientBoostingClassifier:
    """Fit a balanced histogram gradient boosting classifier."""
    model = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=7,
    )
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


def isolation_predictions(model: IsolationForest, features) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, anomaly scores) with 1 = predicted fraud."""
    raw = model.predict(features)
    labels = (raw == -1).astype(int)
    scores = -model.decision_function(features)
    return labels, scores


@dataclass
class ReconstructionAutoencoder:
    """Bottleneck MLP autoencoder trained on normal transactions to score reconstruction error."""

    estimator: MLPRegressor
    threshold: float

    def anomaly_scores(self, features) -> np.ndarray:
        """Return per-row mean squared reconstruction error (higher = more anomalous)."""
        arr = np.asarray(features, dtype=float)
        reconstructed = self.estimator.predict(arr)
        return np.mean((arr - reconstructed) ** 2, axis=1)

    def predict(self, features) -> tuple[np.ndarray, np.ndarray]:
        """Return (binary labels, reconstruction error scores)."""
        scores = self.anomaly_scores(features)
        labels = (scores >= self.threshold).astype(int)
        return labels, scores


def fit_autoencoder(
    x_train,
    y_train=None,
    *,
    contamination: float = 0.025,
    seed: int = 7,
) -> ReconstructionAutoencoder:
    """Fit a compact bottleneck MLP autoencoder on normal (Class == 0) rows when labels exist."""
    arr = np.asarray(x_train, dtype=float)
    if y_train is not None:
        y_arr = np.asarray(y_train, dtype=int)
        normal = arr[y_arr == 0]
        train_data = normal if len(normal) >= 10 else arr
    else:
        train_data = arr

    n_features = train_data.shape[1]
    bottleneck = max(2, min(4, n_features // 2))
    hidden = (max(bottleneck + 2, n_features), bottleneck, max(bottleneck + 2, n_features))

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        max_iter=300,
        early_stopping=len(train_data) >= 50,
        random_state=seed,
    )
    mlp.fit(train_data, train_data)

    train_recon = mlp.predict(arr)
    train_err = np.mean((arr - train_recon) ** 2, axis=1)
    quantile = min(max(1.0 - float(contamination), 0.5), 0.9999)
    threshold = float(np.quantile(train_err, quantile))
    return ReconstructionAutoencoder(estimator=mlp, threshold=threshold)
