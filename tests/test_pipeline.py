"""Tests for Isolation Forest contamination bounding in the baseline pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detection import pipeline
from fraud_detection.model import fit_isolation_forest as real_fit_isolation_forest
from fraud_detection.synthetic import generate_synthetic


def test_resolve_contamination_preserves_rare_event_rate() -> None:
    # Kaggle creditcard.csv fraud rate is ~0.00172, well below the old 0.01 floor.
    y_train = pd.Series([0] * 9983 + [1] * 17)
    resolved = pipeline.resolve_contamination(y_train)
    assert resolved == pytest.approx(0.0017)
    assert resolved < 0.01


def test_resolve_contamination_clamps_extreme_rates() -> None:
    assert pipeline.resolve_contamination(pd.Series([0, 0, 0, 0])) == pytest.approx(
        pipeline.MIN_CONTAMINATION
    )
    assert pipeline.resolve_contamination(pd.Series([1, 1, 1, 0])) == pytest.approx(
        pipeline.MAX_CONTAMINATION
    )


def test_resolve_contamination_accepts_auto_and_explicit_values() -> None:
    y_train = pd.Series([0, 0, 0, 1])
    assert pipeline.resolve_contamination(y_train, "auto") == "auto"
    assert pipeline.resolve_contamination(y_train, 0.005) == pytest.approx(0.005)
    assert pipeline.resolve_contamination(y_train, 0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [0.0, -0.01, 0.51, "invalid", True])
def test_resolve_contamination_rejects_invalid_values(bad: object) -> None:
    y_train = pd.Series([0, 0, 1])
    with pytest.raises(ValueError, match="contamination"):
        pipeline.resolve_contamination(y_train, bad)  # type: ignore[arg-type]


def test_run_baselines_passes_uninflated_rare_contamination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = generate_synthetic(n_rows=2000, fraud_rate=0.002, seed=21)
    seen: list[float | str] = []

    def spy_fit(x_train, *, contamination: float | str = 0.025):
        seen.append(contamination)
        return real_fit_isolation_forest(x_train, contamination=contamination)

    monkeypatch.setattr(pipeline, "fit_isolation_forest", spy_fit)

    metrics = pipeline.run_baselines(frame)

    assert len(seen) == 1
    assert isinstance(seen[0], float)
    assert seen[0] < 0.01
    assert seen[0] == pytest.approx(0.002, abs=0.001)
    assert 0.0 <= metrics["isolation_forest"]["precision"] <= 1.0


def test_run_baselines_handles_high_fraud_rate_without_sklearn_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = generate_synthetic(n_rows=300, fraud_rate=0.7, seed=17)
    seen: list[float | str] = []

    def spy_fit(x_train, *, contamination: float | str = 0.025):
        seen.append(contamination)
        return real_fit_isolation_forest(x_train, contamination=contamination)

    monkeypatch.setattr(pipeline, "fit_isolation_forest", spy_fit)

    metrics = pipeline.run_baselines(frame)

    assert seen == [0.5]
    assert set(metrics) == {"logistic_regression", "isolation_forest"}


def test_run_baselines_supports_auto_contamination() -> None:
    frame = generate_synthetic(n_rows=300, fraud_rate=0.05, seed=9)
    metrics = pipeline.run_baselines(frame, contamination="auto")
    assert set(metrics) == {"logistic_regression", "isolation_forest"}
