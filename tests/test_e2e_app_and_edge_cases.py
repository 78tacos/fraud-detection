"""End-to-end Streamlit AppTest and edge-case tests for Fraud Detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from fraud_detection.data import REPO_ROOT, load_frame
from fraud_detection.evaluate import cost_sensitive_curve, optimal_cost_threshold, tune_threshold
from fraud_detection.features import train_test_scaled
from fraud_detection.model import fit_autoencoder
from fraud_detection.synthetic import generate_synthetic


def test_streamlit_app_end_to_end_and_cost_slider() -> None:
    app_path = REPO_ROOT / "src" / "fraud_detection" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=25)
    assert not at.exception
    assert len(at.metric) >= 8

    fp_sliders = [s for s in at.slider if "False Positive" in s.label]
    assert len(fp_sliders) == 1
    fp_sliders[0].set_value(15.0).run(timeout=25)
    assert not at.exception


def test_constrained_threshold_tuning_and_fallback_fn_cost() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_score = np.array([0.05, 0.12, 0.22, 0.35, 0.55, 0.45, 0.65, 0.75, 0.88, 0.95])

    constrained_p = tune_threshold(y_true, y_score, min_precision=0.9)
    assert constrained_p["precision"] >= 0.9

    constrained_r = tune_threshold(y_true, y_score, min_recall=0.9)
    assert constrained_r["recall"] >= 0.9

    # Fallback fixed fn_cost when amounts=None
    curve = cost_sensitive_curve(y_true, y_score, amounts=None, fp_cost=10.0, fn_cost=200.0)
    assert not curve.empty
    opt = optimal_cost_threshold(y_true, y_score, amounts=None, fp_cost=10.0, fn_cost=200.0)
    assert opt["baseline_cost"] == pytest.approx(1000.0)
    assert opt["expected_cost"] <= opt["baseline_cost"]


def test_unsupervised_autoencoder_and_data_validation(tmp_path: Path) -> None:
    frame = generate_synthetic(n_rows=300, fraud_rate=0.05, seed=31)
    x_train, x_test, _, _ = train_test_scaled(frame)

    # Fit without labels (pure unsupervised mode)
    ae = fit_autoencoder(x_train, y_train=None, contamination=0.05)
    labels, scores = ae.predict(x_test)
    assert len(labels) == len(x_test)
    assert len(scores) == len(x_test)
    assert (scores >= 0).all()

    with pytest.raises(FileNotFoundError):
        load_frame(tmp_path / "missing.csv")

    bad_csv = tmp_path / "no_class.csv"
    bad_csv.write_text("V1,Amount\n0.1,10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Class"):
        load_frame(bad_csv)
