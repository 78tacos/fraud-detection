"""Train/test split and basic scaling for tabular fraud features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SECONDS_PER_DAY = 86_400.0


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature columns from the Class label.

    Raw monotonic ``Time`` (as in Kaggle's ``creditcard.csv``) is dropped and
    replaced with cyclical time-of-day sine/cosine features so models cannot
    exploit absolute elapsed timestamps.
    """
    features = frame.drop(columns=["Class"]).copy()
    if "Time" in features.columns:
        time_col = features.pop("Time")
        if pd.api.types.is_numeric_dtype(time_col):
            radians = 2.0 * np.pi * (time_col.astype(float) % SECONDS_PER_DAY) / SECONDS_PER_DAY
            features["TimeOfDaySin"] = np.sin(radians)
            features["TimeOfDayCos"] = np.cos(radians)
    numeric = features.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("No numeric feature columns found.")
    return numeric, frame["Class"].astype(int)


def train_test_scaled(
    frame: pd.DataFrame, *, test_size: float = 0.3, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a scaled train/test split.

    When a ``Time`` column is present, rows are sorted chronologically and
    split forward-in-time (earlier transactions for training, later for
    testing) to avoid temporal leakage across fraud bursts. If that
    chronological cut drops a label class from either split (for example, a
    fraud burst occurring entirely after the cutoff) and stratification is
    feasible, falls back to a stratified split so supervised models can still
    train and be evaluated. Otherwise a stratified random split is used.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be strictly between 0 and 1, got {test_size!r}")

    if "Time" in frame.columns:
        ordered = frame.sort_values("Time", kind="mergesort")
        features, labels = split_xy(ordered)
        n_rows = len(ordered)
        if n_rows < 2:
            raise ValueError("At least two rows are required for a chronological split.")
        n_test = max(1, min(n_rows - 1, int(round(n_rows * test_size))))
        split_idx = n_rows - n_test
        x_train = features.iloc[:split_idx]
        x_test = features.iloc[split_idx:]
        y_train = labels.iloc[:split_idx]
        y_test = labels.iloc[split_idx:]
        n_classes = int(labels.nunique())
        if n_classes >= 2 and (y_train.nunique() < n_classes or y_test.nunique() < n_classes):
            if (
                int(labels.value_counts().min()) >= 2
                and n_test >= n_classes
                and split_idx >= n_classes
            ):
                x_train, x_test, y_train, y_test = train_test_split(
                    features,
                    labels,
                    test_size=n_test,
                    random_state=seed,
                    stratify=labels,
                )
    else:
        features, labels = split_xy(frame)
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=test_size,
            random_state=seed,
            stratify=labels,
        )
    scaler = StandardScaler()
    x_train_s = pd.DataFrame(
        scaler.fit_transform(x_train), columns=features.columns, index=x_train.index
    )
    x_test_s = pd.DataFrame(scaler.transform(x_test), columns=features.columns, index=x_test.index)
    return x_train_s, x_test_s, y_train, y_test
