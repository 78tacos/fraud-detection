"""Tests for chronological splitting and cyclical time-of-day encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import SECONDS_PER_DAY, split_xy, train_test_scaled
from fraud_detection.pipeline import run_baselines
from fraud_detection.synthetic import generate_synthetic


def test_split_xy_drops_raw_time_and_adds_cyclical_time_of_day() -> None:
    frame = pd.DataFrame(
        {
            "Time": [0.0, SECONDS_PER_DAY / 4, SECONDS_PER_DAY / 2, SECONDS_PER_DAY],
            "V1": [0.1, 0.2, 0.3, 0.4],
            "Amount": [10.0, 20.0, 30.0, 40.0],
            "Class": [0, 1, 0, 0],
        }
    )

    x, y = split_xy(frame)

    assert "Time" not in x.columns
    assert {"TimeOfDaySin", "TimeOfDayCos", "V1", "Amount"} == set(x.columns)
    assert list(y) == [0, 1, 0, 0]
    # 0s and 86400s represent the same time of day (midnight).
    assert x.loc[0, "TimeOfDaySin"] == pytest.approx(0.0, abs=1e-12)
    assert x.loc[0, "TimeOfDayCos"] == pytest.approx(1.0, abs=1e-12)
    assert x.loc[3, "TimeOfDaySin"] == pytest.approx(0.0, abs=1e-12)
    assert x.loc[3, "TimeOfDayCos"] == pytest.approx(1.0, abs=1e-12)
    # 6h -> sin=1, cos=0; 12h -> sin=0, cos=-1.
    assert x.loc[1, "TimeOfDaySin"] == pytest.approx(1.0, abs=1e-12)
    assert x.loc[1, "TimeOfDayCos"] == pytest.approx(0.0, abs=1e-12)
    assert x.loc[2, "TimeOfDaySin"] == pytest.approx(0.0, abs=1e-12)
    assert x.loc[2, "TimeOfDayCos"] == pytest.approx(-1.0, abs=1e-12)


def test_train_test_scaled_splits_chronologically_when_time_present() -> None:
    rng = np.random.default_rng(42)
    n_rows = 200
    times = np.linspace(0.0, 2 * SECONDS_PER_DAY, n_rows)
    # Feature drifts upward over time so we can also confirm scaler fits train only.
    frame = pd.DataFrame(
        {
            "Time": times,
            "V1": np.linspace(0.0, 10.0, n_rows) + rng.normal(0, 0.1, n_rows),
            "Amount": rng.uniform(5.0, 100.0, n_rows),
            "Class": ([0] * 19 + [1]) * 10,
        }
    )
    # Shuffle rows to prove train_test_scaled sorts chronologically before splitting.
    shuffled = frame.sample(frac=1.0, random_state=99)

    x_train, x_test, y_train, y_test = train_test_scaled(shuffled, test_size=0.3)

    assert len(x_train) == 140
    assert len(x_test) == 60
    assert "Time" not in x_train.columns
    assert "Time" not in x_test.columns
    assert {"TimeOfDaySin", "TimeOfDayCos"} <= set(x_train.columns)
    assert shuffled.loc[x_train.index, "Time"].max() <= shuffled.loc[x_test.index, "Time"].min()
    # Scaler fit strictly on x_train: train mean is ~0 while later test values are positive.
    assert x_train["V1"].mean() == pytest.approx(0.0, abs=1e-12)
    assert x_test["V1"].mean() > 1.0
    assert len(y_train) == 140 and len(y_test) == 60


def test_train_test_scaled_stratifies_when_time_absent() -> None:
    frame = generate_synthetic(n_rows=400, fraud_rate=0.05, seed=13)
    assert "Time" not in frame.columns

    x_train, x_test, y_train, y_test = train_test_scaled(frame, test_size=0.25, seed=7)

    assert len(x_train) == 300
    assert len(x_test) == 100
    assert y_train.mean() == pytest.approx(frame["Class"].mean(), abs=0.01)
    assert y_test.mean() == pytest.approx(frame["Class"].mean(), abs=0.01)


@pytest.mark.parametrize("bad_test_size", [0.0, -0.2, 1.0, 1.5])
def test_train_test_scaled_rejects_invalid_test_size(bad_test_size: float) -> None:
    frame = generate_synthetic(n_rows=40, fraud_rate=0.1, seed=3)
    with pytest.raises(ValueError, match="test_size"):
        train_test_scaled(frame, test_size=bad_test_size)


def test_run_baselines_supports_kaggle_style_time_column() -> None:
    frame = generate_synthetic(n_rows=500, fraud_rate=0.04, seed=5)
    frame.insert(0, "Time", np.linspace(0.0, 2 * SECONDS_PER_DAY, len(frame)))

    metrics = run_baselines(frame)

    assert set(metrics) == {"logistic_regression", "isolation_forest"}
    for values in metrics.values():
        assert 0.0 <= values["precision"] <= 1.0
        assert 0.0 <= values["recall"] <= 1.0
        assert 0.0 <= values["average_precision"] <= 1.0


@pytest.mark.parametrize("burst_position", ["late", "early"])
def test_train_test_scaled_falls_back_when_chronological_cut_drops_class(
    burst_position: str,
) -> None:
    rng = np.random.default_rng(123)
    n_rows = 200
    labels = [0] * 180 + [1] * 20 if burst_position == "late" else [1] * 20 + [0] * 180
    frame = pd.DataFrame(
        {
            "Time": np.linspace(0.0, 2 * SECONDS_PER_DAY, n_rows),
            "V1": rng.normal(0.0, 1.0, n_rows) + np.array(labels) * 2.5,
            "V2": rng.normal(0.0, 1.0, n_rows),
            "Amount": rng.uniform(5.0, 200.0, n_rows),
            "Class": labels,
        }
    )

    x_train, x_test, y_train, y_test = train_test_scaled(frame, test_size=0.3, seed=7)

    assert len(x_train) == 140
    assert len(x_test) == 60
    assert y_train.nunique() == 2
    assert y_test.nunique() == 2

    metrics = run_baselines(frame)
    assert set(metrics) == {"logistic_regression", "isolation_forest"}
    for values in metrics.values():
        assert 0.0 <= values["precision"] <= 1.0
        assert 0.0 <= values["recall"] <= 1.0
        assert 0.0 <= values["average_precision"] <= 1.0
