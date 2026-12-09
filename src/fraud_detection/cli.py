"""CLI: run multi-model fraud benchmarks, cost-sensitive tuning, and optional HTML plot export."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from fraud_detection.charts import cost_curve_chart, model_comparison_bar, pr_curve_chart
from fraud_detection.data import kaggle_path_if_present, load_frame
from fraud_detection.pipeline import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="fraud-detection",
        description="Benchmark supervised and unsupervised credit-card fraud models.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional CSV path (defaults to local Kaggle file if present, else synthetic sample).",
    )
    parser.add_argument(
        "--fp-cost",
        type=float,
        default=5.0,
        help="Cost per false-positive alert review in USD (default: 5.0).",
    )
    parser.add_argument(
        "--fn-cost",
        type=float,
        default=150.0,
        help="Fallback cost per missed fraud when Amount column is absent (default: 150.0).",
    )
    parser.add_argument(
        "--export-plots",
        type=Path,
        default=None,
        help="Optional directory to save interactive Plotly HTML charts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the multi-model benchmark and print PR + cost-sensitive evaluation summaries."""
    args = build_parser().parse_args(argv)
    resolved = args.data if args.data is not None else kaggle_path_if_present()
    frame = load_frame(resolved)
    source = str(resolved) if resolved is not None else "bundled synthetic sample"

    print(f"Fraud Detection Benchmark — source: {source}")
    print(f"rows={len(frame)}  fraud_rate={frame['Class'].mean():.4f}  fp_cost=${args.fp_cost:.2f}")
    print()

    result = run_benchmark(frame, fp_cost=args.fp_cost, fn_cost=args.fn_cost)
    print(result.summary_table.to_string(index=False))

    if args.export_plots is not None:
        args.export_plots.mkdir(parents=True, exist_ok=True)
        best_model = str(result.summary_table.iloc[0]["model"])
        pr_path = args.export_plots / "precision_recall_curves.html"
        cost_path = args.export_plots / f"cost_curve_{best_model}.html"
        comp_path = args.export_plots / "model_comparison.html"

        pr_curve_chart(result).write_html(str(pr_path))
        cost_curve_chart(result, best_model).write_html(str(cost_path))
        model_comparison_bar(result).write_html(str(comp_path))
        print()
        print("Exported interactive Plotly HTML charts:")
        for p in (pr_path, cost_path, comp_path):
            print(f"  - {p}")


if __name__ == "__main__":
    main()
