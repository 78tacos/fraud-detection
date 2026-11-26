"""Train/test split and basic scaling for tabular fraud features."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature columns from the Class label."""
    features = frame.drop(columns=["Class"])
    numeric = features.select_dtypes(include="number")
    if numeric.empty:
        raise ValueError("No numeric feature columns found.")
    return numeric, frame["Class"].astype(int)


def train_test_scaled(
    frame: pd.DataFrame, *, test_size: float = 0.3, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a stratified, scaled train/test split."""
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
