import re
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd
import requests
import tldextract
from tqdm import tqdm

SUSPICIOUS_PHRASES = [
    "rapid publication", "fast publication", "within 24 hours", "within 48 hours",
    "within days", "guaranteed acceptance", "high acceptance rate",
    "accepted within", "quick review", "fast track", "24 hour", "48 hour",
]

FAKE_INDEX_CLAIMS = [
    "sjif", "gif", "cosmos if", "drji", "icv", "i2or", "icmje-if",
    "isra-jif", "universal impact factor", "global impact factor",
    "scientific journal impact factor", "cosmos impact factor",
    "international impact factor",
]

LEGITIMACY_PHRASES = [
    "peer review", "peer-review", "editorial board", "ethics committee",
    "cope guidelines", "double-blind", "single-blind", "open peer review", "editor-in-chief",
]

FREE_EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "rediffmail.com", "aol.com", "yandex.com", "mail.com",
]


def rdap_domain_age(domain, cache):
    if domain in cache:
        return cache[domain]
    try:
        r = requests.get(
            f"https://rdap.org/domain/{domain}",
            timeout=5,
            headers={"Accept": "application/rdap+json"},
        )
        if r.status_code != 200:
            cache[domain] = None
            return None
        data = r.json()
        for event in data.get("events", []):
            if event.get("eventAction") == "registration":
                date_str = event.get("eventDate", "")
                if date_str:
                    creation = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                    age_days = (datetime.now(creation.tzinfo) - creation).days
                    cache[domain] = age_days
                    return age_days
    except Exception:
        pass
    cache[domain] = None
    return None


def extract_features(row, cache):
    text = str(row.get("text", "") or "")
    text_lower = text.lower()
    url = row["url"]
    f = {}

    ext = tldextract.extract(url)
    domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    f["domain_length"] = len(ext.domain)
    f["has_digits_in_domain"] = int(any(c.isdigit() for c in ext.domain))
    f["has_hyphens_in_domain"] = int("-" in ext.domain)
    f["is_https"] = int(bool(row.get("has_https", False)))

    f["text_length"] = len(text)
    f["word_count"] = len(text.split())

    f["suspicious_phrase_count"] = sum(1 for p in SUSPICIOUS_PHRASES if p in text_lower)
    f["fake_index_claim_count"] = sum(1 for p in FAKE_INDEX_CLAIMS if p in text_lower)
    f["has_rapid_pub"] = int(any(p in text_lower for p in
                                 ["rapid publication", "fast publication", "24 hour", "48 hour"]))
    f["has_guarantee"] = int("guaranteed acceptance" in text_lower)

    f["legitimacy_phrase_count"] = sum(1 for p in LEGITIMACY_PHRASES if p in text_lower)
    f["mentions_doaj"] = int("doaj" in text_lower)
    f["mentions_scopus"] = int("scopus" in text_lower)
    f["mentions_wos"] = int("web of science" in text_lower or "wos" in text_lower)
    f["mentions_peer_review"] = int("peer review" in text_lower or "peer-review" in text_lower)
    f["mentions_ethics"] = int("ethics" in text_lower or "cope" in text_lower)

    f["has_issn"] = int(bool(re.search(r"\b\d{4}-\d{3}[\dXx]\b", text)))
    f["mentions_apc"] = int("apc" in text_lower or "article processing charge" in text_lower)
    f["mentions_usd"] = int("usd" in text_lower or "$" in text)

    emails = re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text_lower)
    f["email_count"] = len(set(emails))
    f["has_free_email"] = int(any(d in "".join(emails) for d in FREE_EMAIL_DOMAINS))
    age = rdap_domain_age(domain, cache)
    f["domain_age_days"] = age if age is not None else float("nan")
    f["has_whois"] = int(age is not None)

    f["url"] = row["url"]
    f["url_norm"] = row.get("url_norm", "")
    f["journal_name"] = row.get("journal_name", "")
    f["label"] = row["label"]

    return f


def main():
    IN = "data/final_dataset_v2.csv"
    CACHE = "data/domain_age_cache.json"
    OUT = "data/features_v2.csv"

    print(f"Loading {IN}...")
    df = pd.read_csv(IN)
    print(f"  {len(df)} journals")

    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            cache = json.load(f)
        print(f"  Loaded {len(cache)} cached domain ages")

    print("Extracting features...")
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        rows.append(extract_features(row, cache))

    with open(CACHE, "w") as f:
        json.dump(cache, f)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"Saved {len(out)} rows to {OUT}")
    print(f"  Domain age coverage: {out['has_whois'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()
