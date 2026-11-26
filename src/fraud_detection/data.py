"""Load either the bundled synthetic sample or a locally downloaded Kaggle file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = REPO_ROOT / "data" / "sample" / "synthetic_creditcard.csv"
KAGGLE_CANDIDATES = (
    REPO_ROOT / "data" / "raw" / "creditcard.csv",
    REPO_ROOT / "data" / "raw" / "creditcardfraud" / "creditcard.csv",
)


def load_frame(path: str | Path | None = None) -> pd.DataFrame:
    """Load a fraud dataset, defaulting to the synthetic sample.

    The table must include a ``Class`` column (1 = fraud) and at least one
    numeric feature column.
    """
    resolved = Path(path) if path is not None else SAMPLE_PATH
    if not resolved.exists():
        raise FileNotFoundError(
            f"Dataset not found at {resolved}. Run scripts/download_data.py "
            "for the Kaggle file, or python -m fraud_detection.generate_sample to "
            "rebuild the sample."
        )
    frame = pd.read_csv(resolved)
    if "Class" not in frame.columns:
        raise ValueError(f"{resolved} must include a Class column (1 = fraud).")
    return frame


def kaggle_path_if_present() -> Path | None:
    """Return a downloaded Kaggle CSV path if one exists under data/raw/."""
    for candidate in KAGGLE_CANDIDATES:
        if candidate.exists():
            return candidate
    return None
