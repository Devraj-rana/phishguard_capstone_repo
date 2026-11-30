"""
FastAPI Service for PhishGuard — Phishing Email Detector.
Exposes / (Precision/Recall Dashboard + Live Email Analyzer), /metrics, /health, and /predict.
"""

import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from src.features import extract_url_and_text_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "phishguard_model.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
UI_PATH = Path(__file__).resolve().parent / "index.html"

with MODEL_PATH.open("r", encoding="utf-8") as f:
    MODEL = json.load(f)
with METRICS_PATH.open("r", encoding="utf-8") as f:
    METRICS = json.load(f)

VOCAB = MODEL["vocab"]
IDF = np.asarray(MODEL["idf"], dtype=float)
NUM_COLS = MODEL["url_text_cols"]
NUM_MEAN = np.asarray(MODEL["num_mean"], dtype=float)
NUM_STD = np.asarray(MODEL["num_std"], dtype=float)
WEIGHTS = np.asarray(MODEL["weights"], dtype=float)
FEATURE_NAMES = [f"tfidf:{token}" for token in VOCAB] + NUM_COLS

if (
    len(IDF) != len(VOCAB)
    or len(NUM_MEAN) != len(NUM_COLS)
    or len(NUM_STD) != len(NUM_COLS)
    or len(WEIGHTS) != len(FEATURE_NAMES)
    or np.any(NUM_STD == 0)
):
    raise RuntimeError("The model artifact contains incompatible feature dimensions")

app = FastAPI(
    title="PhishGuard AI",
    version="1.0.0",
    description="Email risk scoring using text and URL structure features.",
)


class EmailPayload(BaseModel):
    subject: str = Field(default="", max_length=998)
    body: str = Field(min_length=1, max_length=50_000)
    threshold: float = Field(default=MODEL["default_threshold"], ge=0.0, le=1.0)

    @field_validator("subject")
    @classmethod
    def normalize_subject(cls, value: str) -> str:
        return value.strip()

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Email body must not be blank")
        return value


class FeatureDriver(BaseModel):
    feature: str
    contribution: float


class PredictionResponse(BaseModel):
    phishing_probability: float
    verdict: str
    threshold_used: float
    extracted_signals: dict[str, int | float]
    top_drivers: list[FeatureDriver]

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {"status": "ok", "model": "L2 Logistic Regression (NLP + URL)", "threshold": MODEL["default_threshold"]}


@app.get("/metrics")
def get_metrics():
    return METRICS


@app.post("/predict", response_model=PredictionResponse)
def predict_email(payload: EmailPayload):
    feats = extract_url_and_text_features(payload.subject, payload.body)
    tokens = feats["clean_text"].split()

    txt_vec = np.zeros(len(VOCAB), dtype=float)
    if tokens:
        for w in tokens:
            if w in VOCAB:
                txt_vec[VOCAB[w]] += 1.0
        txt_vec = (txt_vec / len(tokens)) * IDF
        norm = np.linalg.norm(txt_vec)
        if norm > 0:
            txt_vec /= norm

    num_raw = np.array([feats[column] for column in NUM_COLS], dtype=float)
    num_scaled = (num_raw - NUM_MEAN) / NUM_STD

    x = np.concatenate([txt_vec, num_scaled])
    z = float(np.clip(x @ WEIGHTS + MODEL["bias"], -30, 30))
    prob = float(1.0 / (1.0 + np.exp(-z)))

    is_phishing = prob >= payload.threshold
    verdict = "PHISHING (CREDENTIAL HARVESTING)" if is_phishing else "LEGITIMATE"

    contribs = x * WEIGHTS
    top_idx = np.argsort(np.abs(contribs))[::-1][:4]
    drivers = [{"feature": FEATURE_NAMES[i], "contribution": round(float(contribs[i]), 3)} for i in top_idx]

    return {
        "phishing_probability": round(prob, 4),
        "verdict": verdict,
        "threshold_used": payload.threshold,
        "extracted_signals": {column: feats[column] for column in NUM_COLS},
        "top_drivers": drivers,
    }
