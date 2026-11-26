#!/usr/bin/env python3
"""Download instructions (and an optional Kaggle CLI helper) for the public dataset.

This repository does not vendor the Kaggle Credit Card Fraud Detection dataset.
Use one of the options below. Downloaded files go to data/raw/, which is gitignored.

Option 1 — Kaggle CLI (recommended):

    pip install kaggle
    # Place kaggle.json in ~/.kaggle/ (chmod 600). Never commit that file.
    kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw --unzip

Option 2 — manual download:

    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
    Save creditcard.csv under data/raw/

Option 3 — synthetic data only (already bundled for demos and tests):

    python -m fraud_detection.generate_sample
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"


def main() -> int:
    """Try the Kaggle CLI if it is installed and configured; otherwise print help."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = RAW_DIR / "creditcard.csv"
    if existing.exists():
        print(f"Already present: {existing}")
        return 0
    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "mlg-ulb/creditcardfraud",
                "-p",
                str(RAW_DIR),
                "--unzip",
            ],
            check=True,
        )
    except FileNotFoundError:
        print(__doc__)
        print("The kaggle CLI is not installed. Use Option 1 or 2 above.")
        return 1
    except subprocess.CalledProcessError as exc:
        print(__doc__)
        print(f"Kaggle download failed ({exc}). Check that kaggle.json is configured.")
        return 1
    print(f"Download complete. Place or confirm creditcard.csv under {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
