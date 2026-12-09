# Plan: Fraud Detection

**Status: v1 complete.** All four models, PR curve plots, threshold tuning, cost-sensitive dollar-loss evaluation, interactive Streamlit + Plotly explorer, model card, and CI are implemented and tested offline on synthetic data.

This page collects the plan for this project in one place. It combines the original project idea (November 26, 2026) with the feature checklist in the [README](../README.md).

## Goal

Credit-card fraud and anomaly detection that flags suspicious transactions, with the precision and recall tradeoffs explained in the README. Of the four fintech portfolio projects, this one shows the most "data science" skill.

## Features

Status matches the README checklist.

### Completed

- [x] Synthetic imbalanced dataset generator (for tests and demos)
- [x] Download script / instructions for the public Kaggle dataset
- [x] Chronological train/test split with cyclical time-of-day encoding and train-only scaling
- [x] Logistic regression baseline (supervised)
- [x] Isolation Forest baseline (unsupervised anomaly detection)
- [x] Additional models: HistGradientBoostingClassifier and MLP Reconstruction Autoencoder
- [x] Precision, recall, F1, average precision (PR AUC), and ROC AUC reporting
- [x] Precision-recall curve plots and threshold tuning
- [x] Cost-sensitive evaluation (false negative dollar loss vs. false positive review cost)
- [x] Interactive Streamlit + Plotly explorer (`src/fraud_detection/app.py`) and CLI HTML plot export
- [x] Model card documenting limitations and leakage risks ([docs/MODEL_CARD.md](MODEL_CARD.md))
- [x] README explanation of precision/recall tradeoffs
- [x] GitHub Actions CI (`ruff` + `pytest`)

## Tech stack

Python, pandas, NumPy, scikit-learn, Plotly, and Streamlit.

## Data rules

- **Synthetic sample:** `data/sample/synthetic_creditcard.csv`, clearly fake and safe to commit. Rebuild it with `python -m fraud_detection.generate_sample`.
- **Kaggle Credit Card Fraud Detection** (mlg-ulb/creditcardfraud): follow `scripts/download_data.py`. It needs a Kaggle account and local API credentials. Never commit `kaggle.json` or `.env`. The dataset stays under gitignored `data/raw/`.

## How to run

See [README: How to run](../README.md#how-to-run).
