"""Interactive Plotly visualizations for fraud detection PR curves and cost analysis."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from fraud_detection.pipeline import BenchmarkResult

MODEL_COLORS = {
    "logistic_regression": "#2563eb",
    "hist_gradient_boosting": "#10b981",
    "isolation_forest": "#f59e0b",
    "autoencoder": "#8b5cf6",
}


def pr_curve_chart(benchmark: BenchmarkResult) -> go.Figure:
    """Multi-model Precision-Recall curve plot with prevalence baseline."""
    fig = go.Figure()
    for name, mb in benchmark.models.items():
        ap = mb.default_metrics.get("average_precision", 0.0)
        color = MODEL_COLORS.get(name, "#334155")
        fig.add_trace(
            go.Scatter(
                name=f"{name} (AP={ap:.3f})",
                x=mb.pr_curve["recall"],
                y=mb.pr_curve["precision"],
                mode="lines",
                line={"width": 2.5, "color": color},
                customdata=mb.pr_curve["threshold"],
                hovertemplate=(
                    f"<b>{name}</b><br>Recall: %{{x:.3f}}<br>"
                    "Precision: %{y:.3f}<br>Threshold: %{customdata:.4f}<extra></extra>"
                ),
            )
        )
    fig.add_hline(
        y=benchmark.prevalence,
        line_dash="dash",
        line_color="#94a3b8",
        annotation_text=f"Baseline prevalence ({benchmark.prevalence:.3f})",
        annotation_position="bottom right",
    )
    fig.update_layout(
        xaxis_title="Recall (Fraud Caught)",
        yaxis_title="Precision (Alert Accuracy)",
        xaxis_range=[0, 1.02],
        yaxis_range=[0, 1.05],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=400,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def cost_curve_chart(benchmark: BenchmarkResult, model_name: str) -> go.Figure:
    """Expected dollar loss vs decision threshold for a selected model."""
    mb = benchmark.models[model_name]
    df = mb.cost_curve
    opt = mb.cost_optimal
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Total Expected Cost",
            x=df["threshold"],
            y=df["expected_cost"],
            mode="lines",
            line={"color": "#2563eb", "width": 3},
            hovertemplate="Threshold: %{x:.4f}<br>Total Cost: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="False Negative Loss (Missed Fraud)",
            x=df["threshold"],
            y=df["fn_loss"],
            mode="lines",
            line={"color": "#ef4444", "width": 2, "dash": "dot"},
            hovertemplate="FN Loss: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="False Positive Cost (Review Friction)",
            x=df["threshold"],
            y=df["fp_loss"],
            mode="lines",
            line={"color": "#f59e0b", "width": 2, "dash": "dash"},
            hovertemplate="FP Cost: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name=f"Optimal (${opt['expected_cost']:,.0f})",
            x=[opt["threshold"]],
            y=[opt["expected_cost"]],
            mode="markers",
            marker={"size": 11, "color": "#10b981", "symbol": "star"},
            hovertemplate=(
                f"<b>Optimal Threshold: {opt['threshold']:.4f}</b><br>"
                f"Min Cost: ${opt['expected_cost']:,.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Decision Threshold",
        yaxis_title="Expected Loss (USD)",
        yaxis_tickprefix="$",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=390,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def model_comparison_bar(benchmark: BenchmarkResult) -> go.Figure:
    """Grouped bar chart comparing AP, Tuned F1, Precision, and Recall across models."""
    df = benchmark.summary_table
    fig = go.Figure()
    for col, label, color in (
        ("average_precision", "PR AUC (AP)", "#2563eb"),
        ("tuned_f1", "Tuned F1", "#10b981"),
        ("tuned_precision", "Precision", "#0ea5e9"),
        ("tuned_recall", "Recall", "#f59e0b"),
    ):
        fig.add_trace(
            go.Bar(
                name=label,
                x=df["model"],
                y=df[col],
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group",
        xaxis_title="Model",
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=360,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig


def score_distribution_chart(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    model_name: str,
    threshold: float,
) -> go.Figure:
    """Overlapping score histograms for Legitimate vs Fraud transactions with threshold line."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            name="Legitimate (Class=0)",
            x=y_score[y_true == 0],
            opacity=0.65,
            marker_color="#0ea5e9",
            histnorm="probability density",
            nbinsx=35,
        )
    )
    fig.add_trace(
        go.Histogram(
            name="Fraud (Class=1)",
            x=y_score[y_true == 1],
            opacity=0.65,
            marker_color="#ef4444",
            histnorm="probability density",
            nbinsx=35,
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#0f172a",
        annotation_text=f"Threshold ({threshold:.3f})",
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title=f"{model_name} Score",
        yaxis_title="Density",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        height=350,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    return fig
