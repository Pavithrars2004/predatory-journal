import os
import re
import time
import hashlib
import random
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

RAW_DIR = "data/raw"
OUT_DIR = "data"
SCRAPED_DIR = "data/scraped"
os.makedirs(SCRAPED_DIR, exist_ok=True)

STEM_KEYWORDS = [
    "computer", "engineer", "mathemat", "inform", "technol", "science",
    "algorithm", "data", "software", "electric", "electron", "physic",
    "chemistry", "biolog", "medic", "health", "artificial", "intelligence",
    "machine learning", "cyber", "network", "robot", "system", "digit",
    "agricult", "industr", "energy", "environmental", "pharmac", "nutrition",
]

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120",
]


def normalize_url(url):
    if pd.isna(url):
        return None
    url = str(url).strip().lower()
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    return url.rstrip("/")


def is_stem(subject):
    if pd.isna(subject):
        return False
    s = str(subject).lower()
    return any(k in s for k in STEM_KEYWORDS)


def url_hash(url):
    return hashlib.md5(url.encode()).hexdigest()[:12]


def scrape_one(row):
    url = row["url"]
    h = url_hash(str(url))
    out_path = os.path.join(SCRAPED_DIR, f"{h}.json")
    if os.path.exists(out_path):
        return ("cached", None)

    result = {
        "url": url,
        "url_norm": row["url_norm"],
        "journal_name": row["journal_name"],
        "label": row["label"],
        "source": row["source"],
        "scraped_at": datetime.utcnow().isoformat(),
        "success": False,
        "error": None,
        "text": None,
        "text_length": 0,
        "has_https": False,
    }
    try:
        u = str(url).strip()
        if not u.startswith("http"):
            u = "http://" + u
        headers = {"User-Agent": random.choice(USER_AGENTS)}
        r = requests.get(u, headers=headers, timeout=15, allow_redirects=True, verify=False)
        result["has_https"] = r.url.startswith("https://")
        if r.status_code == 200:
            soup = BeautifulSoup(r.content, "lxml")
            for s in soup(["script", "style", "noscript"]):
                s.decompose()
            text = " ".join(soup.get_text(separator=" ", strip=True).split())
            result["text"] = text[:10000]
            result["text_length"] = len(text)
            if len(text) >= 100:
                result["success"] = True
            else:
                result["error"] = "text_too_short"
        else:
            result["error"] = f"http_{r.status_code}"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)[:100]}"

    with open(out_path, "w") as f:
        json.dump(result, f, ensure_ascii=False)
    return ("scraped" if result["success"] else "failed", result.get("error"))


def main():
    print("Loading raw sources...")
    safe_raw = pd.read_excel(f"{RAW_DIR}/final_safe_journals.xlsx")
    risky_raw = pd.read_excel(f"{RAW_DIR}/risky_bealls_dataset.xlsx")
    print(f"  DOAJ: {len(safe_raw)} Safe journals")
    print(f"  Beallslist: {len(risky_raw)} High Risk journals")

    safe_stem = safe_raw[safe_raw["subjects"].apply(is_stem)].copy()
    print(f"  DOAJ after STEM filter: {len(safe_stem)}")

    safe_clean = safe_stem[["journal_name", "url"]].copy()
    safe_clean["label"] = "Safe"
    safe_clean["source"] = "DOAJ"

    risky_clean = risky_raw[["journal_name", "url"]].copy()
    risky_clean["label"] = "High Risk"
    risky_clean["source"] = "Beall_archive"

    safe_clean["url_norm"] = safe_clean["url"].apply(normalize_url)
    risky_clean["url_norm"] = risky_clean["url"].apply(normalize_url)
    safe_clean = safe_clean.dropna(subset=["url_norm"]).drop_duplicates(subset="url_norm")
    risky_clean = risky_clean.dropna(subset=["url_norm"]).drop_duplicates(subset="url_norm")
    cross = set(safe_clean["url_norm"]) & set(risky_clean["url_norm"])
    safe_clean = safe_clean[~safe_clean["url_norm"].isin(cross)]
    risky_clean = risky_clean[~risky_clean["url_norm"].isin(cross)]
    print(f"  After dedup: {len(safe_clean)} Safe + {len(risky_clean)} High Risk")

    safe_sample = safe_clean.sample(n=min(5000, len(safe_clean)), random_state=42)
    all_urls = pd.concat([safe_sample, risky_clean], ignore_index=True)
    print(f"Total to scrape: {len(all_urls)}")

    print("Scraping (8 workers)...")
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    stats = {"scraped": 0, "cached": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(scrape_one, row): i for i, row in all_urls.iterrows()}
        for fut in tqdm(as_completed(futures), total=len(futures)):
            status, _ = fut.result()
            stats[status] = stats.get(status, 0) + 1
    print(f"Done. {stats}")

    print("Consolidating...")
    rows = []
    for fname in os.listdir(SCRAPED_DIR):
        with open(os.path.join(SCRAPED_DIR, fname)) as f:
            d = json.load(f)
            if d["success"] and d["text_length"] >= 50:
                rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/final_dataset_v2.csv", index=False)
    print(f"Saved {len(df)} journals to {OUT_DIR}/final_dataset_v2.csv")
    print(f"  Safe: {(df['label'] == 'Safe').sum()}")
    print(f"  High Risk: {(df['label'] == 'High Risk').sum()}")


if __name__ == "__main__":
    main()
