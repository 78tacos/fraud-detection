"""Tests for multi-model fraud benchmark, threshold tuning, cost curves, and Plotly charts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

from fraud_detection.charts import (
    cost_curve_chart,
    model_comparison_bar,
    pr_curve_chart,
    score_distribution_chart,
)
from fraud_detection.cli import main as cli_main
from fraud_detection.evaluate import (
    cost_sensitive_curve,
    optimal_cost_threshold,
    precision_recall_table,
    tune_threshold,
)
from fraud_detection.pipeline import run_benchmark
from fraud_detection.synthetic import generate_synthetic


def test_threshold_tuning_and_cost_sensitive_evaluation() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    y_score = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.4, 0.6, 0.75, 0.85, 0.95])
    amounts = np.array([20, 30, 15, 40, 25, 50, 200, 350, 500, 400], dtype=float)

    pr = precision_recall_table(y_true, y_score)
    assert {"threshold", "precision", "recall", "f1"} <= set(pr.columns)

    tuned = tune_threshold(y_true, y_score)
    assert tuned["f1"] == pytest.approx(1.0)

    curve = cost_sensitive_curve(y_true, y_score, amounts=amounts, fp_cost=5.0)
    assert not curve.empty

    opt = optimal_cost_threshold(y_true, y_score, amounts=amounts, fp_cost=5.0)
    assert opt["baseline_cost"] == pytest.approx(1450.0)
    assert opt["expected_cost"] == pytest.approx(0.0)
    assert opt["savings_pct"] == pytest.approx(100.0)


def test_run_benchmark_all_four_models_and_charts(tmp_path: Path) -> None:
    frame = generate_synthetic(n_rows=600, fraud_rate=0.05, seed=11)
    bench = run_benchmark(frame, fp_cost=5.0, fn_cost=150.0)

    expected_models = {
        "logistic_regression",
        "hist_gradient_boosting",
        "isolation_forest",
        "autoencoder",
    }
    assert set(bench.models) == expected_models
    assert len(bench.summary_table) == 4
    assert bench.models["hist_gradient_boosting"].default_metrics["average_precision"] > (
        bench.prevalence
    )

    figs = [
        pr_curve_chart(bench),
        cost_curve_chart(bench, "logistic_regression"),
        model_comparison_bar(bench),
        score_distribution_chart(
            bench.y_test,
            bench.models["logistic_regression"].y_score,
            model_name="logistic_regression",
            threshold=bench.models["logistic_regression"].cost_optimal["threshold"],
        ),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1

    plot_dir = tmp_path / "plots"
    cli_main(["--export-plots", str(plot_dir)])
    assert (plot_dir / "precision_recall_curves.html").is_file()
    assert (plot_dir / "model_comparison.html").is_file()
