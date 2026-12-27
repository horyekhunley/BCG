"""Dataset loading and stratified splitting for PowerCo churn modeling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data_for_predictions.csv"


def load_modeling_dataset(
    csv_path: Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load engineered features, target churn labels, IDs, and net_margin."""
    df = pd.read_csv(csv_path)
    drop_cols = [col for col in df.columns if col.startswith("Unnamed:") or col in {"id", "churn"}]

    y = df["churn"].astype(int)
    ids = df["id"].astype(str) if "id" in df.columns else pd.Series(df.index.astype(str))
    net_margin = (
        pd.to_numeric(df["net_margin"], errors="coerce").fillna(0.0)
        if "net_margin" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    X = df.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce").fillna(0.0)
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
