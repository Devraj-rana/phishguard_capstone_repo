import re
from urllib.parse import urlparse

URGENCY_WORDS = {
    "urgent", "immediately", "suspended", "locked", "expire", "within",
    "hours", "action", "required", "alert", "unauthorized", "deadline",
}
CREDENTIAL_WORDS = {
    "password", "login", "verify", "confirm", "credential", "account",
    "signin", "otp", "banking", "mailbox", "security", "sso",
}
SUSPICIOUS_TLDS = {".xyz", ".top", ".tk", ".ru", ".info", ".click", ".gq"}


def extract_url_and_text_features(subject: str, body: str) -> dict:
    raw_text = f"{subject} {body}"
    urls = re.findall(r"https?://[^\s<>\"']+", raw_text)
    clean_body = re.sub(r"<[^>]+>", " ", body)
    clean_text = re.sub(r"https?://[^\s<>\"']+", " ", f"{subject} {clean_body}")
    tokens = re.findall(r"[a-zA-Z]+", clean_text.lower())

    url_count = len(urls)
    has_ip = 0
    has_at = 0
    max_len = 0
    max_subdomains = 0
    suspicious_tld = 0
    non_https = 0

    for url in urls:
        max_len = max(max_len, len(url))
        if "@" in url:
            has_at = 1
        if url.startswith("http://"):
            non_https = 1
        parsed = urlparse(url)
        host = parsed.netloc.split("@")[-1].split(":")[0]
        if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host):
            has_ip = 1
        else:
            parts = host.split(".")
            max_subdomains = max(max_subdomains, max(len(parts) - 2, 0))
        if any(host.endswith(tld) for tld in SUSPICIOUS_TLDS):
            suspicious_tld = 1

    urgency_hits = sum(1 for token in tokens if token in URGENCY_WORDS)
    credential_hits = sum(1 for token in tokens if token in CREDENTIAL_WORDS)
    uppercase_count = sum(1 for char in raw_text if char.isupper())
    uppercase_ratio = uppercase_count / max(len(raw_text), 1)

    return {
        "clean_text": " ".join(tokens),
        "url_count": url_count,
        "has_ip_url": has_ip,
        "has_at_symbol": has_at,
        "url_length_max": max_len,
        "subdomain_depth_max": max_subdomains,
        "suspicious_tld_flag": suspicious_tld,
        "non_https_flag": non_https,
        "urgency_keyword_count": urgency_hits,
        "credential_keyword_count": credential_hits,
        "uppercase_ratio": round(uppercase_ratio, 4),
        "exclamation_count": raw_text.count("!"),
    }
