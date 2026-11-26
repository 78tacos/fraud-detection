"""Generate a clearly fake, imbalanced credit-card-like dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COUNT = 8


def generate_synthetic(n_rows: int = 800, fraud_rate: float = 0.025, seed: int = 7) -> pd.DataFrame:
    """Return a numeric feature table with a rare ``Class`` fraud label.

    Features are anonymous V1..Vn style values, similar in shape to the Kaggle
    Credit Card Fraud dataset, but they are simulated and not derived from it.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n_rows * fraud_rate))
    n_ok = n_rows - n_fraud

    ok = rng.normal(loc=0.0, scale=1.0, size=(n_ok, FEATURE_COUNT))
    fraud = rng.normal(loc=2.2, scale=1.3, size=(n_fraud, FEATURE_COUNT))
    amounts_ok = rng.lognormal(mean=3.2, sigma=0.6, size=n_ok)
    amounts_fraud = rng.lognormal(mean=4.0, sigma=0.9, size=n_fraud)

    features = np.vstack([ok, fraud])
    amounts = np.concatenate([amounts_ok, amounts_fraud])
    labels = np.concatenate([np.zeros(n_ok, dtype=int), np.ones(n_fraud, dtype=int)])
    columns = [f"V{i}" for i in range(1, FEATURE_COUNT + 1)]
    frame = pd.DataFrame(features, columns=columns)
    frame["Amount"] = amounts.round(2)
    frame["Class"] = labels
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def write_synthetic(path: str | Path, **kwargs) -> Path:
    """Write a synthetic CSV to ``path`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_synthetic(**kwargs).to_csv(path, index=False)
    return path


def main() -> None:
    """Write the default bundled sample when this module is run directly."""
    from fraud_detection.generate_sample import main as generate_main

    generate_main()


if __name__ == "__main__":
    main()
