"""Business ROI simulation, threshold optimization, and permutation feature importance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, precision_score, recall_score


def simulate_retention_roi(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    net_margin: pd.Series | np.ndarray,
    *,
    discount_rate: float = 0.20,
    outreach_cost: float = 15.0,
    save_rate: float = 0.45,
    thresholds: np.ndarray | list[float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sweep probability thresholds to maximize expected net retention value."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    margins = np.maximum(np.asarray(net_margin, dtype=float), 0.0)

    rows: list[dict[str, float]] = []
    for threshold in (np.linspace(0.10, 0.90, 17) if thresholds is None else thresholds):
        targeted = p_arr >= threshold
        true_positives = targeted & (y_arr == 1)
        false_positives = targeted & (y_arr == 0)

        saved_margin = float(save_rate * (1.0 - discount_rate) * margins[true_positives].sum())
        cannibalization = float(discount_rate * margins[false_positives].sum())
        contact_cost = float(outreach_cost * targeted.sum())
        net_value = saved_margin - cannibalization - contact_cost

        y_pred = targeted.astype(int)
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "targeted_customers": int(targeted.sum()),
                "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
                "saved_margin": round(saved_margin, 2),
                "cannibalization_cost": round(cannibalization, 2),
                "outreach_cost": round(contact_cost, 2),
                "net_retention_value": round(net_value, 2),
            }
        )

    sweep = pd.DataFrame(rows)
    best_row = sweep.loc[sweep["net_retention_value"].idxmax()].to_dict()
    return sweep, best_row


def compute_feature_importance(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    top_n: int = 12,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute PR-AUC permutation importance on the holdout test set."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=random_state,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return importance.sort_values(by="importance_mean", ascending=False).head(top_n).reset_index(drop=True)
