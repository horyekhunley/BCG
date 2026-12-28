"""CLI entrypoint to train PowerCo churn models, optimize ROI, and export report artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from powerco_churn.business import compute_feature_importance, simulate_retention_roi
from powerco_churn.data import DEFAULT_DATA_PATH, load_modeling_dataset, split_dataset
from powerco_churn.modeling import build_models, evaluate_models


REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"


def run_pipeline(data_path: Path = DEFAULT_DATA_PATH, reports_dir: Path = REPORTS_DIR) -> dict:
    """Execute training, evaluation, ROI optimization, and chart generation."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    X, y, _, net_margin = load_modeling_dataset(data_path)
    X_train, X_test, y_train, y_test, _, margin_test = split_dataset(X, y, net_margin)

    leaderboard, best_name, best_model, best_probs = evaluate_models(X_train, y_train, X_test, y_test)
    # Tune the campaign on out-of-fold training predictions.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        build_models()[best_name], X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    train_margin = net_margin.loc[X_train.index]
    roi_sweep, optimal_roi = simulate_retention_roi(y_train, oof_probs, train_margin)
    _, holdout_roi = simulate_retention_roi(
        y_test, best_probs, margin_test, thresholds=[optimal_roi["threshold"]]
    )
    importance = compute_feature_importance(best_model, X_test, y_test, top_n=12)

    # 1. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(y_test, best_probs, name=best_name, ax=ax)
    ax.set_title("PowerCo Churn Prediction — Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(reports_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # 2. Retention ROI vs Threshold
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(roi_sweep["threshold"], roi_sweep["net_retention_value"], marker="o", color="#0f766e")
    ax.axvline(optimal_roi["threshold"], color="#dc2626", linestyle="--", label=f"Optimal ({optimal_roi['threshold']})")
    ax.set_xlabel("Churn Probability Threshold")
    ax.set_ylabel("Expected Net Retention Value ($)")
    ax.set_title("Training OOF Retention Value by Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "retention_roi.png", dpi=150)
    plt.close(fig)

    # 3. Top Churn Drivers (Permutation Importance)
    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = importance.sort_values("importance_mean", ascending=True)
    ax.barh(ordered["feature"], ordered["importance_mean"], color="#2563eb")
    ax.set_xlabel("Mean PR-AUC Decrease (Permutation Importance)")
    ax.set_title(f"Top Churn Drivers ({best_name})")
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    summary = {
        "best_model": best_name,
        "leaderboard": leaderboard.to_dict(orient="records"),
        "optimal_roi": optimal_roi,
        "holdout_roi": holdout_roi,
        "threshold_selection": "out-of-fold training predictions",
        "top_features": importance.head(10).to_dict(orient="records"),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps(result, indent=2))
