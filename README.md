# PowerCo Customer Churn Prediction & Retention ROI

## Executive Summary

This project predicts customer churn for **PowerCo** (a power and gas utility) and translates model probabilities into a **profit-maximizing retention campaign**.

The original notebook baseline (`Task 4 - modeling_starter.ipynb`) achieved **90.4% accuracy** but only **4.9% recall**—missing 95% of churning customers due to the ~10% class imbalance. By refactoring into a reproducible Python package (`src/powerco_churn/`), benchmarking class-balanced models with 5-fold stratified CV, and optimizing the decision threshold against retention economics:

* **Recall improved from 4.9% → 37.5%** (`random_forest_balanced`, PR-AUC **0.2883**, ROC-AUC **0.6967**) and up to **50.1%** with `hist_gradient_boosting`.
* **Positive Campaign ROI:** Sweeping probability thresholds against a 20% retention discount, \$15 outreach cost, and 45% save rate identifies **threshold `0.70`** (targeting 42 high-risk customers at **66.7% precision**) as optimal, generating **+\$574.41 net retention value** on the 25% holdout set (**\$1,646.16** saved margin).

## Model Benchmark (5-Fold Stratified CV + 25% Holdout)

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`random_forest_balanced`** | 0.2544 | **0.2883** | **0.6967** | 0.2737 | 0.3746 | **0.3163** |
| `hist_gradient_boosting` | **0.2648** | 0.2361 | 0.6739 | 0.1831 | 0.5014 | 0.2683 |
| `logistic_regression` | 0.1711 | 0.1700 | 0.6442 | 0.1415 | **0.6141** | 0.2300 |

## Visual Results

### Precision-Recall Curve
![Precision-Recall Curve](reports/pr_curve.png)

### Retention Campaign ROI by Probability Threshold
![Retention ROI](reports/retention_roi.png)

### Top Churn Drivers (Permutation Importance on PR-AUC)
![Feature Importance](reports/feature_importance.png)

**Top drivers:** `margin_net_pow_ele`, `margin_gross_pow_ele`, `months_activ`, `origin_up`, `cons_12m`, and `months_modif_prod`.

## Project Structure

* `src/powerco_churn/`: Modular data loading (`data.py`), model benchmarking (`modeling.py`), ROI/importance analysis (`business.py`), and CLI pipeline (`train.py`).
* `reports/`: Generated `metrics.json`, `pr_curve.png`, `retention_roi.png`, and `feature_importance.png`.
* `tests/test_pipeline.py`: Automated `pytest` suite covering data splitting, model benchmarking, ROI sweep, and artifact export.
* `Task 2 - eda_starter.ipynb`, `Task 3 - feature_engineering.ipynb`, `Task 4 - modeling_starter.ipynb`: Original exploratory notebooks.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m powerco_churn.train
```

Run tests:

```bash
pip install pytest
pytest -v
```
