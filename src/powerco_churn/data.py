"""Dataset loading and stratified splitting for PowerCo churn modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data_for_predictions.csv"


def load_modeling_dataset(
    csv_path: Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load engineered features, target churn labels, IDs, and net_margin."""
    df = pd.read_csv(csv_path)
    drop_cols = [col for col in df.columns if col.startswith("Unnamed:") or col in {"id", "churn"}]

    required = {"churn", "net_margin"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    target = pd.to_numeric(df["churn"], errors="raise")
    if not target.isin([0, 1]).all():
        raise ValueError("churn must contain only binary labels 0 and 1.")
    y = target.astype(int)
    ids = df["id"].astype(str) if "id" in df.columns else pd.Series(df.index.astype(str))
    if ids.duplicated().any():
        raise ValueError("Customer IDs must be unique.")
    net_margin = pd.to_numeric(df["net_margin"], errors="raise")
    X = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Features must be finite. Handle missing values explicitly before training.")
    return X, y, ids, net_margin


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    net_margin: pd.Series,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Create stratified train/test splits while keeping net_margin aligned."""
    return train_test_split(
        X,
        y,
        net_margin,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
