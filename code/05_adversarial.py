import json
import copy
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier

FEATURE_COLS = [
    "domain_length", "has_digits_in_domain", "has_hyphens_in_domain", "is_https",
    "text_length", "word_count",
    "suspicious_phrase_count", "fake_index_claim_count", "has_rapid_pub", "has_guarantee",
    "legitimacy_phrase_count", "mentions_doaj", "mentions_scopus", "mentions_wos",
    "mentions_peer_review", "mentions_ethics",
    "has_issn", "mentions_apc", "mentions_usd",
    "email_count", "has_free_email", "domain_age_days", "has_whois",
]


def main():
    tr = pd.read_csv("data/features_v2.csv")
    tr["domain_age_days"] = tr["domain_age_days"].fillna(tr["domain_age_days"].median())
    y_tr = (tr["label"] == "High Risk").astype(int).values
    X_tr_tab = tr[FEATURE_COLS].values
    emb_tr = np.load("data/cached_embeddings/all_frozen_embeddings.npy")
    X_tr = np.hstack([X_tr_tab, emb_tr])
    model = CatBoostClassifier(random_seed=42, verbose=0)
    model.fit(X_tr, y_tr)

    ex = pd.read_csv("data/external_test/external_test_with_features.csv")
    ex["domain_age_days"] = ex["domain_age_days"].fillna(tr["domain_age_days"].median())
    y_ex = (ex["label"] == "High Risk").astype(int).values
    emb_ex = np.load("data/external_test/external_embeddings.npy")

    X_clean = np.hstack([ex[FEATURE_COLS].values, emb_ex])
    acc_clean = accuracy_score(y_ex, model.predict(X_clean))

    results = {"clean_accuracy": round(acc_clean, 4)}

    def apply_attack(fn):
        ex_a = ex.copy()
        fn(ex_a)
        X = np.hstack([ex_a[FEATURE_COLS].values, emb_ex])
        return accuracy_score(y_ex, model.predict(X))

    def A(df):
        df["mentions_doaj"] = 1
        df["mentions_scopus"] = 1
        df["mentions_peer_review"] = 1
        df["legitimacy_phrase_count"] += 3
    results["attack_A_fake_legitimacy_injection"] = round(apply_attack(A), 4)

    def B(df):
        df["suspicious_phrase_count"] = 0
        df["has_rapid_pub"] = 0
        df["has_guarantee"] = 0
    results["attack_B_suspicious_removal"] = round(apply_attack(B), 4)

    def C(df):
        df["fake_index_claim_count"] += 3
    results["attack_C_fake_index_injection"] = round(apply_attack(C), 4)

    atks = ["attack_A_fake_legitimacy_injection",
            "attack_B_suspicious_removal",
            "attack_C_fake_index_injection"]
    results["mean_adversarial_accuracy"] = round(np.mean([results[k] for k in atks]), 4)

    with open("results/adversarial_robustness.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/adversarial_robustness.json")


if __name__ == "__main__":
    main()
