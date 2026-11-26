"""Rebuild the bundled synthetic sample CSV."""

from __future__ import annotations

from fraud_detection.data import SAMPLE_PATH
from fraud_detection.synthetic import write_synthetic


def main() -> None:
    path = write_synthetic(SAMPLE_PATH)
    print(f"Wrote synthetic sample to {path}")


if __name__ == "__main__":
    main()
