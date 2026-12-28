"""Model training, stratified cross-validation, and imbalanced-classification evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Return candidate classifiers configured for imbalanced churn prediction."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, str, Any, np.ndarray]:
    """Train candidate models, benchmark on CV PR-AUC & test metrics, and return the best."""
    models = build_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    rows: list[dict[str, Any]] = []
    scores: dict[str, float] = {}
    for name, model in models.items():
        score = float(cross_val_score(
            model, X_train, y_train, cv=cv, scoring="average_precision"
        ).mean())
        scores[name] = score
        rows.append({"model": name, "cv_pr_auc": round(score, 4)})

    # Select using training folds only. Keep full precision for selection.
    best_name = max(scores, key=scores.get)
    best_model = models[best_name].fit(X_train, y_train)
    best_probs = best_model.predict_proba(X_test)[:, 1]
    y_pred = (best_probs >= 0.5).astype(int)
    leaderboard = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    metrics = {
        "test_pr_auc": round(float(average_precision_score(y_test, best_probs)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, best_probs)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }
    for key, value in metrics.items():
        leaderboard[key] = pd.Series(
            [value if name == best_name else None for name in leaderboard["model"]], dtype=object
        )
    return leaderboard, best_name, best_model, best_probs
