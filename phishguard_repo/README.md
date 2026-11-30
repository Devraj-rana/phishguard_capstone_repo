# PhishGuard AI — Phishing Email Detector

**Problem Statement:**
Small businesses and organizational IT teams need better ways to identify credential-harvesting phishing emails. PhishGuard combines TF-IDF text features and URL structure features with L2-regularized Logistic Regression to estimate a configurable phishing risk score.

## Project Structure
```
phishguard_repo/
├── .python-version       # Python runtime used by Vercel
├── .vercelignore         # Excludes training-only files from deployment
├── app/
│   ├── api.py            # FastAPI service (/, /metrics, /health, /predict)
│   └── index.html        # Precision/Recall dashboard + Live Email Analyzer UI
├── data/                 # Raw & cleaned 1,000-email corpus + EDA summary JSON
├── figures/              # EDA & 5-fold CV comparison plots
├── models/               # Serialized TF-IDF + Logistic Regression weights
├── reports/              # Precision, Recall, F1, ROC-AUC metrics JSON
├── src/
│   ├── data_prep.py      # HTML stripping, deduplication, URL & NLP feature extraction
│   ├── features.py       # Runtime-only text and URL feature extraction
│   └── train_eval.py     # Template-grouped 5-fold CV & fixed-threshold evaluation
├── tests/
├── pyproject.toml        # Vercel FastAPI entrypoint
├── requirements.txt      # Runtime dependencies
└── requirements-training.txt # Local training and development dependencies
```

The included corpus is synthetic. Evaluation holds out email-template families
between folds to reduce template leakage, but the reported scores are not a
substitute for validation on a separate, real-world labeled dataset.
The model's default threshold is configurable; the current report evaluates
the selected model at fixed thresholds and does not claim calibrated probabilities.

## Quickstart
```bash
pip install -r requirements-training.txt
python3 src/data_prep.py
python3 src/train_eval.py
uvicorn app.api:app --reload
```

Run the focused tests with:
```bash
python -m unittest discover -s tests -v
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Deploy to Vercel

The Vercel entrypoint is configured as `app.api:app`; Vercel installs only the
runtime dependencies in `requirements.txt`. Training and plotting dependencies
are kept in `requirements-training.txt` for local development.

From the project root, use the Vercel CLI to link the project and create a
deployment:
```bash
npx vercel
```

Review Vercel's deployment and data-handling settings before publishing. Do not
submit sensitive email content to a public demo.
