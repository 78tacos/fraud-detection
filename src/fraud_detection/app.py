"""Interactive Streamlit explorer for Fraud Detection PR curves and cost-sensitive thresholds.

Run with:

    streamlit run src/fraud_detection/app.py
"""

from __future__ import annotations

import streamlit as st

from fraud_detection.charts import (
    cost_curve_chart,
    model_comparison_bar,
    pr_curve_chart,
    score_distribution_chart,
)
from fraud_detection.data import kaggle_path_if_present, load_frame
from fraud_detection.pipeline import run_benchmark


def main() -> None:
    """Render the interactive Fraud Detection benchmark dashboard."""
    st.set_page_config(page_title="Fraud Detection Benchmark", layout="wide")
    st.title("Credit-Card Fraud & Anomaly Detection")
    st.caption(
        "Precision-Recall curves, threshold tuning, and dollar-loss optimization across "
        "supervised and unsupervised models."
    )

    kaggle = kaggle_path_if_present()
    frame = load_frame(kaggle)
    source = str(kaggle) if kaggle is not None else "Bundled Synthetic Sample"

    with st.sidebar:
        st.header("Evaluation Settings")
        st.caption(f"Dataset: **{source}** ({len(frame):,} rows)")
        fp_cost = st.slider(
            "False Positive review cost ($)", min_value=1.0, max_value=50.0, value=5.0
        )
        fn_cost = st.slider(
            "Fallback False Negative cost ($)", min_value=25.0, max_value=500.0, value=150.0
        )

    benchmark = run_benchmark(frame, fp_cost=float(fp_cost), fn_cost=float(fn_cost))
    best_row = benchmark.summary_table.iloc[0]
    best_name = str(best_row["model"])
    best_opt = benchmark.models[best_name].cost_optimal

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Prevalence", f"{benchmark.prevalence * 100:.2f}%")
    c2.metric("Top Model (PR AUC)", best_name)
    c3.metric("Top PR AUC (AP)", f"{float(best_row['average_precision']):.3f}")
    c4.metric("Best Tuned F1", f"{float(best_row['tuned_f1']):.3f}")
    c5.metric(
        "Cost Savings vs Baseline",
        f"${best_opt['savings']:,.0f}",
        delta=f"{best_opt['savings_pct']:.1f}%",
    )

    tab_pr, tab_cost, tab_dist = st.tabs(
        ["Precision-Recall & Models", "Cost-Sensitive Thresholding", "Score Distributions"]
    )

    with tab_pr:
        left, right = st.columns(2)
        with left:
            st.subheader("Precision-Recall Curves")
            st.plotly_chart(pr_curve_chart(benchmark), width="stretch")
        with right:
            st.subheader("Model Comparison")
            st.plotly_chart(model_comparison_bar(benchmark), width="stretch")
        st.dataframe(benchmark.summary_table, width="stretch", hide_index=True)

    with tab_cost:
        selected = st.selectbox(
            "Inspect cost curve for model",
            options=list(benchmark.models.keys()),
            index=list(benchmark.models.keys()).index(best_name),
        )
        mb = benchmark.models[selected]
        opt = mb.cost_optimal
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Optimal Threshold", f"{opt['threshold']:.4f}")
        m2.metric("Minimum Expected Loss", f"${opt['expected_cost']:,.2f}")
        m3.metric("No-Model Fraud Loss", f"${opt['baseline_cost']:,.2f}")
        m4.metric("Dollar Savings", f"${opt['savings']:,.2f} ({opt['savings_pct']:.1f}%)")
        st.plotly_chart(cost_curve_chart(benchmark, selected), width="stretch")

    with tab_dist:
        dist_model = st.selectbox(
            "Inspect score separation for model",
            options=list(benchmark.models.keys()),
            key="dist_model",
        )
        mb_d = benchmark.models[dist_model]
        st.plotly_chart(
            score_distribution_chart(
                benchmark.y_test,
                mb_d.y_score,
                model_name=dist_model,
                threshold=mb_d.cost_optimal["threshold"],
            ),
            width="stretch",
        )


if __name__ == "__main__":
    main()
