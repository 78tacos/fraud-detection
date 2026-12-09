# Model Card: Credit-Card Fraud & Anomaly Detection

## Model Overview

This repository benchmarks four complementary fraud-detection approaches on highly imbalanced tabular transaction data:

| Model | Paradigm | Strengths | Limitations |
| --- | --- | --- | --- |
| `logistic_regression` | Supervised (linear, balanced) | Fast, interpretable, well-calibrated probabilities | Misses nonlinear feature interactions |
| `hist_gradient_boosting` | Supervised (GBDT, balanced) | Captures nonlinear patterns & interactions; strong PR AUC | Requires labeled fraud history; can overfit small samples |
| `isolation_forest` | Unsupervised anomaly detection | Detects novel fraud patterns without labels | Lower precision when legitimate outliers exist |
| `autoencoder` | Unsupervised (MLP reconstruction error) | Learns normal transaction manifold; flags structural anomalies | Sensitive to feature scaling and rare legitimate bursts |

## Intended Use

- Educational & portfolio demonstration of imbalanced classification, precision-recall evaluation, and cost-sensitive decision thresholding.
- **Not intended for production payment authorization** without live feature engineering (velocity/graph features), continuous retraining, human-in-the-loop review queues, and regulatory/PCI compliance.

## Metrics & Why PR AUC Beats ROC AUC

In real card-fraud datasets (e.g., Kaggle `mlg-ulb/creditcardfraud`, ~0.17% fraud), true negatives dominate the confusion matrix. A model can achieve >0.95 ROC AUC while generating an unusable flood of false-positive alerts. Therefore, evaluation prioritizes:

1. **Average Precision (PR AUC)** — summarizes precision across all recall levels relative to base prevalence.
2. **F1-tuned & constraint-tuned thresholds** — explicit tradeoffs between analyst alert volume (precision) and fraud caught (recall).
3. **Expected Dollar Loss** — minimizes `FP * review_cost + sum(FN_amounts)` rather than treating all errors equally.

## Data Leakage & Evaluation Risks

- **Temporal leakage:** Fraud often arrives in bursts on compromised cards. When a `Time` column is present, `train_test_scaled` enforces a **chronological forward split** (never random shuffle) and drops raw monotonic `Time`, replacing it with cyclical `TimeOfDaySin`/`TimeOfDayCos`.
- **Scaler leakage:** `StandardScaler` is fit strictly on `x_train` and applied to `x_test`.
- **Threshold leakage:** In production, decision thresholds should be tuned on a separate validation split rather than the final holdout test set.
- **Concept & adversarial drift:** Fraudsters adapt to static rules and models; production systems require rolling backtests and drift monitoring.
- **Delayed labels:** Chargebacks can take 30–90 days to surface, meaning recent "legitimate" training labels may contain unreported fraud.

## Data Governance

- Only synthetic data (`data/sample/synthetic_creditcard.csv`) is committed to this repository.
- Public Kaggle data stays in gitignored `data/raw/`. Never commit real cardholder data or API credentials.
