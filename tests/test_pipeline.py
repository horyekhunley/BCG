import numpy as np
import pandas as pd

from powerco_churn.business import simulate_retention_roi
from powerco_churn.data import load_modeling_dataset, split_dataset
from powerco_churn.modeling import evaluate_models
from powerco_churn.train import run_pipeline


def _make_synthetic_csv(tmp_path, n_rows: int = 120):
    rng = np.random.default_rng(42)
    churn = np.array([1] * (n_rows // 5) + [0] * (n_rows - n_rows // 5))
    rng.shuffle(churn)
    df = pd.DataFrame(
        {
            "Unnamed: 0": np.arange(n_rows),
            "id": [f"cust_{i}" for i in range(n_rows)],
            "cons_12m": rng.normal(5.0, 1.0, n_rows) + churn * 1.2,
            "net_margin": rng.uniform(50.0, 500.0, n_rows),
            "months_activ": rng.integers(6, 72, n_rows),
            "churn": churn,
        }
    )
    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_load_and_split_dataset(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path)
    X, y, ids, margin = load_modeling_dataset(csv_path)
    assert "id" not in X.columns
    assert "churn" not in X.columns
    assert "Unnamed: 0" not in X.columns
    assert len(X) == len(y) == len(ids) == len(margin) == 120

    X_train, X_test, y_train, y_test, _, _ = split_dataset(X, y, margin, test_size=0.25)
    assert len(X_train) == 90
    assert len(X_test) == 30
    assert abs(y_train.mean() - y_test.mean()) < 0.05


def test_evaluate_models_and_roi_sweep(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path)
    X, y, _, margin = load_modeling_dataset(csv_path)
    X_train, X_test, y_train, y_test, _, margin_test = split_dataset(X, y, margin)

    leaderboard, best_name, _, best_probs = evaluate_models(
        X_train, y_train, X_test, y_test, cv_splits=3
    )
    assert len(leaderboard) == 3
    assert best_name in set(leaderboard["model"])

    sweep, optimal = simulate_retention_roi(y_test, best_probs, margin_test)
    assert len(sweep) == 17
    assert "net_retention_value" in optimal


def test_run_pipeline_exports_artifacts(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path)
    reports_dir = tmp_path / "reports"
    summary = run_pipeline(data_path=csv_path, reports_dir=reports_dir)

    assert "best_model" in summary
    assert (reports_dir / "metrics.json").is_file()
    assert (reports_dir / "pr_curve.png").is_file()
    assert (reports_dir / "retention_roi.png").is_file()
    assert (reports_dir / "feature_importance.png").is_file()


def test_selected_model_uses_cv_and_threshold_is_fixed(tmp_path):
    csv_path = _make_synthetic_csv(tmp_path)
    X, y, _, margin = load_modeling_dataset(csv_path)
    X_train, X_test, y_train, y_test, _, margin_test = split_dataset(X, y, margin)
    board, selected, _, probs = evaluate_models(X_train, y_train, X_test, y_test, cv_splits=3)
    assert selected == board.iloc[0]["model"]
    assert board["test_pr_auc"].notna().sum() == 1
    sweep, result = simulate_retention_roi(y_test, probs, margin_test, thresholds=[0.7])
    assert len(sweep) == 1
    assert result["threshold"] == 0.7


def test_invalid_features_are_rejected(tmp_path):
    import pytest

    path = _make_synthetic_csv(tmp_path)
    df = pd.read_csv(path)
    df["cons_12m"] = df["cons_12m"].astype(object)
    df.loc[0, "cons_12m"] = "invalid"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_modeling_dataset(path)
