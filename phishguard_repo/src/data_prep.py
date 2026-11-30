"""
PhishGuard Data Preparation, Cleaning, and NLP + URL Feature Engineering.
Generates a realistic 1,000-email corpus (600 legitimate, 400 credential-harvesting phishing)
with realistic overlap (legitimate security notices + stealthy HTTPS phishing),
HTML noise, injected duplicates, and missing subjects.
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .features import extract_url_and_text_features
else:
    from features import extract_url_and_text_features

SEED = 42
rng = np.random.default_rng(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PHISH_TEMPLATES = [
    ("URGENT: Your {brand} account has been suspended #{ref}", "<html><body>Dear user, we detected unauthorized login attempts. <b>Verify your password</b> within 24 hours or your {brand} mailbox will be locked: {url}</body></html>"),
    ("Action Required: {brand} Password Expiry Notice #{ref}", "Your {brand} corporate credentials expire today. Click here to confirm your login and OTP immediately: {url}"),
    ("Security Alert: Confirm your {brand} banking details #{ref}", "Unusual sign-in detected from a new device. Reset your password and verify account ownership now at {url} !!"),
    ("Final Reminder: {brand} Account Deactivation #{ref}", "Failure to update your billing and login credentials within 12 hours will result in permanent suspension. Proceed to {url}"),
    ("IT Helpdesk: Mandatory {brand} SSO Re-authentication #{ref}", "All staff must re-verify their {brand} SSO password and security token before 5 PM today. Sign in here: {url}"),
    ("Shared Document: {brand} Q4 Compensation Review #{ref}", "HR shared an encrypted file requiring your {brand} work email sign-in to view. Open document: {url}"),
    ("Voicemail Notification from {brand} Reception #{ref}", "You have 1 new missed audio message (duration 0:42). Sign in to listen: {url}"),
]

LEGIT_TEMPLATES = [
    ("Weekly Project Sync & Notes #{ref}", "Hi team, attached are the action items from today's sprint review. Let me know if you need any updates before Thursday. Reference: {url}"),
    ("Your {brand} monthly invoice is ready #{ref}", "Hello, your monthly statement for {brand} is available in your billing portal. No action is needed if autopay is enabled. View details: {url}"),
    ("Lunch & Learn: Intro to Data Pipelines #{ref}", "Join us this Friday at 12:30 PM in Room 4B for a walkthrough of our new ETL architecture. Slides will be posted at {url}"),
    ("Quarterly Security & Password Training Reminder #{ref}", "Please complete your annual compliance module and verify your SSO training status by Friday via the internal portal: {url}"),
    ("Order Confirmation #{ref}", "Thank you for your order. Your package is scheduled to arrive on Tuesday. Track your shipment status anytime at {url}"),
    ("Urgent: Server Maintenance Window Tonight #{ref}", "Action required for engineering leads: please confirm your staging services are paused before 11 PM UTC. Status page: {url}"),
    ("Your {brand} Login Security Summary #{ref}", "You recently updated your account recovery email. If this was you, no action is needed. Review settings at {url}"),
]

PHISH_URLS = [
    "http://192.168.44.12/login/verify-account",
    "http://secure-login-update.xyz/auth/signin?ref=mail",
    "http://microsoft-support@account-verify.top/reset",
    "https://portal-auth-check.tk/confirm/credentials",
    "http://sso-gateway-alert.info/oauth/token/verify",
    "https://accounts-recovery-center.click/password",
    "https://login-portal-cloud-auth.com/workspace/verify",  # stealthy .com HTTPS phishing
]

LEGIT_URLS = [
    "https://docs.company.com/engineering/sprint-notes",
    "https://billing.stripe.com/invoices/monthly",
    "https://intranet.org/events/lunch-and-learn",
    "https://learn.microsoft.com/training/security",
    "https://orders.amazon.com/tracking/84920",
    "https://status.company.com/maintenance/schedule",
]

BRANDS = ["Microsoft 365", "Google Workspace", "Okta", "Payroll", "Corporate Mail", "CloudBank"]


def generate_raw_emails(n_legit: int = 600, n_phish: int = 400) -> pd.DataFrame:
    rows = []
    for i in range(n_legit):
        subj_t, body_t = LEGIT_TEMPLATES[i % len(LEGIT_TEMPLATES)]
        brand = BRANDS[i % len(BRANDS)]
        url = LEGIT_URLS[i % len(LEGIT_URLS)]
        ref = 10000 + i
        rows.append({
            "email_id": f"MSG-L-{i:04d}",
            "template_group": f"legit-{i % len(LEGIT_TEMPLATES)}",
            "subject": subj_t.format(brand=brand, ref=ref),
            "body": body_t.format(brand=brand, url=url),
            "label": 0,
        })
    for i in range(n_phish):
        subj_t, body_t = PHISH_TEMPLATES[i % len(PHISH_TEMPLATES)]
        brand = BRANDS[i % len(BRANDS)]
        url = PHISH_URLS[i % len(PHISH_URLS)]
        ref = 50000 + i
        rows.append({
            "email_id": f"MSG-P-{i:04d}",
            "template_group": f"phish-{i % len(PHISH_TEMPLATES)}",
            "subject": subj_t.format(brand=brand, ref=ref),
            "body": body_t.format(brand=brand, url=url),
            "label": 1,
        })

    df = pd.DataFrame(rows)
    # Inject duplicates and missing subjects to exercise data-cleaning behavior.
    dups = df.sample(n=12, random_state=SEED)
    df = pd.concat([df, dups], ignore_index=True)
    miss_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[miss_idx, "subject"] = np.nan
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def preprocess_corpus(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    raw_count = len(df_raw)
    missing_subjects = int(df_raw["subject"].isna().sum())
    df = df_raw.copy()
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df = df.drop_duplicates(subset=["subject", "body"]).reset_index(drop=True)
    duplicates_removed = raw_count - len(df)

    extracted = [extract_url_and_text_features(r["subject"], r["body"]) for _, r in df.iterrows()]
    feat_df = pd.DataFrame(extracted)
    out_df = pd.concat([df[["email_id", "template_group", "label"]], feat_df], axis=1)

    summary = {
        "raw_emails": int(raw_count),
        "duplicates_removed": int(duplicates_removed),
        "missing_subjects_imputed": missing_subjects,
        "clean_emails": int(len(out_df)),
        "legitimate_count": int((out_df["label"] == 0).sum()),
        "phishing_count": int((out_df["label"] == 1).sum()),
        "phishing_rate": round(float(out_df["label"].mean()), 4),
        "engineered_url_text_features": [c for c in feat_df.columns if c != "clean_text"],
    }
    return out_df, summary


def make_eda_figure(df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10.5})
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), dpi=220)

    legit = df[df["label"] == 0]
    phish = df[df["label"] == 1]

    metrics = ["Urgency\nKeywords", "Credential\nKeywords", "Non-HTTPS\nURL (x10)", "Suspicious\nTLD (x10)"]
    legit_vals = [
        legit["urgency_keyword_count"].mean(),
        legit["credential_keyword_count"].mean(),
        legit["non_https_flag"].mean() * 10,
        legit["suspicious_tld_flag"].mean() * 10,
    ]
    phish_vals = [
        phish["urgency_keyword_count"].mean(),
        phish["credential_keyword_count"].mean(),
        phish["non_https_flag"].mean() * 10,
        phish["suspicious_tld_flag"].mean() * 10,
    ]

    x = np.arange(len(metrics))
    w = 0.34
    axes[0].bar(x - w/2, legit_vals, w, label="Legitimate", color="#0284C7")
    axes[0].bar(x + w/2, phish_vals, w, label="Phishing", color="#DC2626")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, fontsize=9)
    axes[0].set_ylabel("Mean Count / Scaled Rate")
    axes[0].set_title("NLP & URL Signal Separation", fontsize=11, fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].hist(legit["url_length_max"], bins=15, alpha=0.72, color="#0284C7", label="Legitimate")
    axes[1].hist(phish["url_length_max"], bins=15, alpha=0.72, color="#DC2626", label="Phishing")
    axes[1].set_title("Max URL Length Distribution", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("URL Length (characters)")
    axes[1].set_ylabel("Email Count")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "eda_phishing_signals.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raw_df = generate_raw_emails()
    raw_df.to_csv(os.path.join(DATA_DIR, "emails_raw.csv"), index=False)
    clean_df, summary = preprocess_corpus(raw_df)
    clean_df.to_csv(os.path.join(DATA_DIR, "emails_clean.csv"), index=False)
    with open(os.path.join(DATA_DIR, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    make_eda_figure(clean_df)
    print("Data prep complete:", json.dumps(summary, indent=2))
