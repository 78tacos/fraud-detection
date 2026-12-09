# Fraud Detection

**Status: active / v1**

Project plan: [docs/PLAN.md](docs/PLAN.md) | Model card: [docs/MODEL_CARD.md](docs/MODEL_CARD.md)

A credit-card fraud and anomaly detection benchmark with a precision/recall and cost-sensitive decision focus on highly imbalanced transaction data. Runs offline on bundled **synthetic** data by default, and automatically switches to the public Kaggle Credit Card Fraud Detection dataset if downloaded locally under `data/raw/`.

This repository does **not** include the Kaggle Credit Card Fraud Detection dataset.

## Features

- [x] Synthetic imbalanced dataset generator (`python -m fraud_detection.generate_sample`)
- [x] Download script / instructions for the public Kaggle dataset (`scripts/download_data.py`)
- [x] Chronological train/test split (when `Time` is present) with cyclical time-of-day encoding and train-only scaling
- [x] Four benchmarked models: Logistic Regression, HistGradientBoostingClassifier, Isolation Forest, and a scikit-learn MLP Reconstruction Autoencoder
- [x] Precision, recall, F1, average precision (PR AUC), and ROC AUC reporting
- [x] Precision-recall curve plots and F1 / constraint-based threshold tuning
- [x] Cost-sensitive evaluation (false-negative transaction dollar loss vs. false-positive review cost)
- [x] Interactive Streamlit + Plotly explorer (`src/fraud_detection/app.py`) and CLI HTML plot export
- [x] Model card documenting limitations and leakage risks ([docs/MODEL_CARD.md](docs/MODEL_CARD.md))
- [x] GitHub Actions CI (`ruff` + `pytest`)

## Precision vs. Recall Tradeoffs in Fraud Detection

In real card-fraud streams, legitimate transactions outnumber fraud by roughly 500:1 (~0.17% prevalence). That extreme imbalance creates two practical consequences:

1. **Accuracy and ROC AUC are misleading.** Predicting "legitimate" on every transaction yields 99.8% accuracy, and a model can score >0.95 ROC AUC while still flooding fraud analysts with false alerts. **Average Precision (PR AUC)** directly reflects how much precision is preserved as recall increases.
2. **Every threshold is a business cost tradeoff.**
   - **Lowering the threshold** increases **recall** (catching more fraudulent charges and avoiding chargeback losses) at the expense of **precision** (declining legitimate cards, increasing manual review cost and customer churn).
   - **Raising the threshold** increases **precision** (fewer false declines) at the expense of **recall** (letting high-value fraud slip through).
   - Rather than relying on a default `0.5` cutoff, `fraud_detection.evaluate.optimal_cost_threshold` explicitly minimizes `FP * fp_cost + sum(FN_amounts)` to select the dollar-optimal operating point.

## Tech stack

- Python 3.11+, pandas, NumPy, scikit-learn
- Plotly + Streamlit for interactive PR curves, cost curves, and score distributions

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the multi-model CLI benchmark
python -m fraud_detection

# Export interactive Plotly HTML plots (PR curves, cost curve, model comparison)
python -m fraud_detection --fp-cost 5 --export-plots plots

# Launch the interactive Streamlit explorer
streamlit run src/fraud_detection/app.py

# Lint and test
ruff check .
pytest
```

## Data sources

- **Synthetic sample:** `data/sample/synthetic_creditcard.csv` is generated, clearly fake, and safe to commit. Rebuild it with `python -m fraud_detection.generate_sample`.
- **Kaggle Credit Card Fraud Detection** (mlg-ulb/creditcardfraud): follow `scripts/download_data.py`. Requires a Kaggle account and local API credentials (never commit `kaggle.json` or `.env`). The dataset stays under gitignored `data/raw/`.

## License

MIT
