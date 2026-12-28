# PowerCo Customer Churn Prediction & Retention ROI

## Executive Summary

PowerCo predicts customer churn and simulates the economics of a retention campaign. Models are selected by five-fold training cross-validation using average precision. The campaign threshold is selected from out-of-fold training predictions and evaluated once on the held-out set.

## Model Benchmark

| Model | CV average precision | Holdout average precision | Holdout ROC-AUC |
| --- | ---: | ---: | ---: |
| Hist gradient boosting | 0.2648 | 0.2361 | 0.6739 |
| Random forest | 0.2544 | — | — |
| Logistic regression | 0.1712 | — | — |

The selected threshold was 0.80. On the holdout it targeted one customer and produced a simulated net value of $83.65 under the stated assumptions. This is a very small targeted sample and should not be treated as a reliable estimate of campaign impact. The training out-of-fold sweep and fixed-threshold holdout results are stored separately in `reports/metrics.json`.

The model assumes a 20% discount, $15 outreach cost and a 45% save rate. Validate these assumptions with an experiment before making business decisions. Feature availability at prediction time requires a separate audit. The existing holdout was previously used for model selection, so a fresh independent dataset is needed for an unbiased final estimate.

## Visual Results

### Precision-Recall Curve
![Precision-Recall Curve](reports/pr_curve.png)

### Training Out-of-Fold Retention Value by Threshold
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
