"""
PhishGuard model training, template-grouped cross-validation, and evaluation.
Builds TF-IDF (unigrams) + 11 engineered URL/structural features and compares:
1. Keyword Rule Baseline
2. Multinomial/Gaussian Naive Bayes
3. L2-Regularized Logistic Regression (selected production model)
"""

import os
import json
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "emails_clean.csv")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

URL_TEXT_COLS = [
    "url_count", "has_ip_url", "has_at_symbol", "url_length_max",
    "subdomain_depth_max", "suspicious_tld_flag", "non_https_flag",
    "urgency_keyword_count", "credential_keyword_count",
    "uppercase_ratio", "exclamation_count",
]


def stratified_group_kfold(
    y: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y)
    groups = np.asarray(groups)
    if len(y) != len(groups):
        raise ValueError("y and groups must contain the same number of rows")
    if k < 2:
        raise ValueError("k must be at least 2")
    if any(len(np.unique(y[groups == group])) != 1 for group in np.unique(groups)):
        raise ValueError("Each group must contain samples from only one class")

    labels = np.unique(y)
    fold_groups: list[list[np.ndarray]] = [[] for _ in range(k)]
    rng = np.random.default_rng(seed)

    for label in labels:
        label_groups = np.unique(groups[y == label])
        if len(label_groups) < k:
            raise ValueError(f"Each class must have at least {k} distinct groups")

        group_indices = [np.flatnonzero(groups == group) for group in label_groups]
        rng.shuffle(group_indices)
        group_indices.sort(key=len, reverse=True)

        fold_counts = np.zeros(k, dtype=int)
        for indices in group_indices:
            fold = int(np.argmin(fold_counts))
            fold_groups[fold].append(indices)
            fold_counts[fold] += len(indices)

    all_indices = np.arange(len(y))
    splits = []
    for groups_in_fold in fold_groups:
        test_indices = np.sort(np.concatenate(groups_in_fold))
        train_indices = np.setdiff1d(all_indices, test_indices)
        splits.append((train_indices, test_indices))
    return splits


def build_tfidf_vocab(texts: list[str], max_features: int = 80) -> tuple[dict, np.ndarray]:
    df_counts = Counter()
    for t in texts:
        for tok in set(t.split()):
            df_counts[tok] += 1
    most_common = [w for w, _ in df_counts.most_common(max_features)]
    vocab = {w: idx for idx, w in enumerate(most_common)}
    n = len(texts)
    idf = np.array([np.log((1 + n) / (1 + df_counts[w])) + 1.0 for w in most_common])
    return vocab, idf


def transform_tfidf(texts: list[str], vocab: dict, idf: np.ndarray) -> np.ndarray:
    mat = np.zeros((len(texts), len(vocab)), dtype=float)
    for i, t in enumerate(texts):
        toks = t.split()
        if not toks:
            continue
        counts = Counter(toks)
        for w, c in counts.items():
            if w in vocab:
                mat[i, vocab[w]] = (c / len(toks)) * idf[vocab[w]]
        norm = np.linalg.norm(mat[i])
        if norm > 0:
            mat[i] /= norm
    return mat


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 2.0) -> tuple[np.ndarray, float]:
    n, d = X.shape

    def loss_grad(params):
        w, b = params[:-1], params[-1]
        z = np.clip(X @ w + b, -30, 30)
        p = expit(z)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * (l2 / n) * np.sum(w ** 2)
        err = (p - y) / n
        return loss, np.append(X.T @ err + (l2 / n) * w, np.sum(err))

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(f"Logistic regression optimization failed: {res.message}")
    return res.x[:-1], float(res.x[-1])


def fit_gaussian_nb(X: np.ndarray, y: np.ndarray):
    classes = [0, 1]
    priors = [np.mean(y == c) for c in classes]
    means = [X[y == c].mean(axis=0) for c in classes]
    vars_ = [X[y == c].var(axis=0) + 1e-3 for c in classes]
    return priors, means, vars_


def predict_gaussian_nb(model, X: np.ndarray) -> np.ndarray:
    priors, means, vars_ = model
    log_probs = []
    for c in [0, 1]:
        lp = np.log(priors[c] + 1e-12) - 0.5 * np.sum(np.log(2 * np.pi * vars_[c]) + ((X - means[c]) ** 2) / vars_[c], axis=1)
        log_probs.append(lp)
    lp0, lp1 = log_probs[0], log_probs[1]
    diff = np.clip(lp1 - lp0, -30, 30)
    return expit(diff)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    ranks = rankdata(y_prob, method="average")
    n1, n0 = np.sum(y_true == 1), np.sum(y_true == 0)
    auc = (np.sum(ranks[y_true == 1]) - n1 * (n1 + 1) / 2.0) / max(n1 * n0, 1)

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def main():
    df = pd.read_csv(DATA_PATH)
    texts = df["clean_text"].fillna("").tolist()
    X_num = df[URL_TEXT_COLS].values.astype(float)
    y = df["label"].values
    groups = df["template_group"].values

    splits = stratified_group_kfold(y, groups, k=5, seed=SEED)
    oof = {
        "Keyword Rule Baseline": np.zeros(len(y)),
        "Gaussian Naive Bayes": np.zeros(len(y)),
        "L2 Logistic Regression": np.zeros(len(y)),
    }

    for tr_idx, va_idx in splits:
        tr_texts = [texts[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        vocab, idf = build_tfidf_vocab(tr_texts, max_features=80)
        X_tr_txt = transform_tfidf(tr_texts, vocab, idf)
        X_va_txt = transform_tfidf(va_texts, vocab, idf)

        mu = X_num[tr_idx].mean(axis=0)
        sd = X_num[tr_idx].std(axis=0) + 1e-8
        X_tr_num = (X_num[tr_idx] - mu) / sd
        X_va_num = (X_num[va_idx] - mu) / sd

        X_tr = np.hstack([X_tr_txt, X_tr_num])
        X_va = np.hstack([X_va_txt, X_va_num])

        # Keyword rule baseline: flag strong urgency/credential combinations or an IP URL.
        rule_scores = (
            (df.iloc[va_idx]["urgency_keyword_count"].values + df.iloc[va_idx]["credential_keyword_count"].values >= 3)
            | (df.iloc[va_idx]["has_ip_url"].values == 1)
        ).astype(float)
        oof["Keyword Rule Baseline"][va_idx] = rule_scores

        # 2. Gaussian Naive Bayes
        nb = fit_gaussian_nb(X_tr, y[tr_idx])
        oof["Gaussian Naive Bayes"][va_idx] = predict_gaussian_nb(nb, X_va)

        # 3. L2 Logistic Regression
        w, b = fit_logistic_l2(X_tr, y[tr_idx], l2=2.0)
        oof["L2 Logistic Regression"][va_idx] = expit(X_va @ w + b)

    results = {name: compute_metrics(y, probs, threshold=0.50) for name, probs in oof.items()}
    tuned_035 = compute_metrics(y, oof["L2 Logistic Regression"], threshold=0.35)

    # Fit full production model for FastAPI
    vocab_full, idf_full = build_tfidf_vocab(texts, max_features=80)
    X_txt_full = transform_tfidf(texts, vocab_full, idf_full)
    mu_full = X_num.mean(axis=0)
    sd_full = X_num.std(axis=0) + 1e-8
    X_num_full = (X_num - mu_full) / sd_full
    X_full = np.hstack([X_txt_full, X_num_full])
    w_full, b_full = fit_logistic_l2(X_full, y, l2=2.0)

    feat_names = [f"tfidf:{w}" for w in vocab_full.keys()] + URL_TEXT_COLS
    top_idx = np.argsort(np.abs(w_full))[::-1][:10]
    top_features = [{"feature": feat_names[i], "weight": round(float(w_full[i]), 4)} for i in top_idx]

    model_artifact = {
        "vocab": vocab_full,
        "idf": idf_full.tolist(),
        "url_text_cols": URL_TEXT_COLS,
        "num_mean": mu_full.tolist(),
        "num_std": sd_full.tolist(),
        "weights": w_full.tolist(),
        "bias": b_full,
        "default_threshold": 0.35,
    }
    with open(os.path.join(MODEL_DIR, "phishguard_model.json"), "w") as f:
        json.dump(model_artifact, f, indent=2)

    report = {
        "cv_models_threshold_0.50": results,
        "selected_model": "L2 Logistic Regression",
        "triage_threshold_0.35": tuned_035,
        "top_predictive_features": top_features,
        "evaluation": {
            "method": "5-fold stratified group cross-validation",
            "grouping": "generated email template family",
            "dataset": "synthetic; external validation is still required",
        },
    }
    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Plot Model Comparison
    plt.rcParams.update({"font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=220)
    names = list(results.keys())
    recalls = [results[m]["recall"] * 100 for m in names]
    precisions = [results[m]["precision"] * 100 for m in names]
    f1s = [results[m]["f1"] * 100 for m in names]

    x = np.arange(len(names))
    bw = 0.25
    ax.bar(x - bw, recalls, bw, label="Recall (%)", color="#0284C7")
    ax.bar(x, precisions, bw, label="Precision (%)", color="#0F766E")
    ax.bar(x + bw, f1s, bw, label="F1 Score (%)", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(["Keyword Rule", "Gaussian NB", "L2 Logistic Reg."])
    ax.set_ylim(50, 105)
    ax.set_ylabel("Score (%)")
    ax.set_title("5-Fold Stratified CV: Precision, Recall & F1", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("Training complete:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
