# Plan: Fraud Detection

**Status: scaffold / WIP.** Baselines run and metrics are wired; the real dataset is downloaded only when you want it.

This page collects the plan for this project in one place. It combines the original project idea (November 26, 2026) with the feature checklist in the [README](../README.md).

## Goal

Credit-card fraud and anomaly detection that flags suspicious transactions, with the precision and recall tradeoffs explained in the README. Of the four fintech portfolio projects, this one shows the most "data science" skill.

## Features

Status matches the README checklist.

### In the scaffold

- [x] Synthetic imbalanced dataset generator (for tests and demos)
- [x] Download script / instructions for the public Kaggle dataset
- [x] Scaled train/test split
- [x] Logistic regression baseline (supervised)
- [x] Isolation Forest baseline (unsupervised anomaly detection)
- [x] Precision, recall, F1, and average precision reporting

### Still to build

- [ ] Precision-recall curve plots and threshold tuning
- [ ] Cost-sensitive evaluation (false negative vs false positive costs)
- [ ] Additional models (gradient boosting, autoencoder)
- [ ] Model card documenting limitations and leakage risks

The README explanation of the precision/recall tradeoffs is part of the original idea, so write it up as the project moves past the scaffold.

## Tech stack

Python, pandas, NumPy, and scikit-learn.

## Data rules

- **Synthetic sample:** `data/sample/synthetic_creditcard.csv`, clearly fake and safe to commit. Rebuild it with `python -m fraud_detection.generate_sample`.
- **Kaggle Credit Card Fraud Detection** (mlg-ulb/creditcardfraud): follow `scripts/download_data.py`. It needs a Kaggle account and local API credentials. Never commit `kaggle.json` or `.env`. The dataset stays under gitignored `data/raw/`.

## How to run

See [README: How to run](../README.md#how-to-run).
