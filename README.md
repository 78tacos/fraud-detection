# Fraud Detection

**Status: scaffold / WIP**

Project plan: [docs/PLAN.md](docs/PLAN.md)

A starter project for credit-card fraud and anomaly detection, with a precision/recall focus on a highly imbalanced label. It is meant as a public portfolio scaffold: baselines run, metrics are wired, and the real dataset is downloaded only when you want it.

This repository does **not** include the Kaggle Credit Card Fraud Detection dataset.

## Planned features

- [x] Synthetic imbalanced dataset generator (for tests and demos)
- [x] Download script / instructions for the public Kaggle dataset
- [x] Scaled train/test split
- [x] Logistic regression baseline (supervised)
- [x] Isolation Forest baseline (unsupervised anomaly detection)
- [x] Precision, recall, F1, and average precision reporting
- [ ] Precision-recall curve plots and threshold tuning
- [ ] Cost-sensitive evaluation (false negative vs false positive costs)
- [ ] Additional models (gradient boosting, autoencoder)
- [ ] Model card documenting limitations and leakage risks

## Tech stack

Python, pandas, NumPy, and scikit-learn.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m fraud_detection
pytest
```

The CLI uses the bundled synthetic sample unless you have downloaded `data/raw/creditcard.csv`.

## Data sources

- **Synthetic sample:** `data/sample/synthetic_creditcard.csv` is generated, clearly fake, and safe to commit. Rebuild it with `python -m fraud_detection.generate_sample`.
- **Kaggle Credit Card Fraud Detection** (mlg-ulb/creditcardfraud): follow `scripts/download_data.py`. Requires a Kaggle account and local API credentials (never commit `kaggle.json` or `.env`). The dataset stays under gitignored `data/raw/`.

## License

MIT
