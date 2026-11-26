"""CLI: evaluate baselines on synthetic data, or a local Kaggle file if present."""

from __future__ import annotations

from fraud_detection.data import kaggle_path_if_present, load_frame
from fraud_detection.pipeline import run_baselines


def main() -> None:
    """Print precision/recall style metrics for the available dataset."""
    kaggle = kaggle_path_if_present()
    frame = load_frame(kaggle)
    source = str(kaggle) if kaggle is not None else "bundled synthetic sample"
    print(f"Fraud detection (scaffold) — source: {source}")
    print(f"rows={len(frame)}  fraud_rate={frame['Class'].mean():.4f}")
    metrics = run_baselines(frame)
    for name, values in metrics.items():
        pretty = ", ".join(f"{key}={value:.3f}" for key, value in values.items())
        print(f"{name}: {pretty}")


if __name__ == "__main__":
    main()
