"""Smoke test: synthetic data trains and reports precision/recall metrics."""

from fraud_detection.pipeline import run_baselines
from fraud_detection.synthetic import generate_synthetic


def test_synthetic_baselines_run() -> None:
    frame = generate_synthetic(n_rows=600, fraud_rate=0.05, seed=11)
    assert frame["Class"].isin([0, 1]).all()
    assert frame["Class"].sum() >= 5
    metrics = run_baselines(frame)
    assert set(metrics) == {"logistic_regression", "isolation_forest"}
    for name, values in metrics.items():
        assert "precision" in values and "recall" in values and "f1" in values
        assert 0.0 <= values["precision"] <= 1.0
        assert 0.0 <= values["recall"] <= 1.0
        # Logistic regression on this separated synthetic set should beat chance.
        if name == "logistic_regression":
            assert values["average_precision"] > frame["Class"].mean()
