import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
)
from catboost import CatBoostClassifier
import lightgbm as lgb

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

    ex = pd.read_csv("data/external_test/external_test_with_features.csv")
    ex["domain_age_days"] = ex["domain_age_days"].fillna(tr["domain_age_days"].median())
    y_ex = (ex["label"] == "High Risk").astype(int).values
    X_ex_tab = ex[FEATURE_COLS].values
    emb_ex = np.load("data/external_test/external_embeddings.npy")
    X_ex = np.hstack([X_ex_tab, emb_ex])

    results = {}
    predictions = {}
    for name, model in [
        ("LightGBM Hybrid", lgb.LGBMClassifier(random_state=42, verbose=-1)),
        ("CatBoost Hybrid", CatBoostClassifier(random_seed=42, verbose=0)),
    ]:
        model.fit(X_tr, y_tr)
        p = model.predict(X_ex)
        proba = model.predict_proba(X_ex)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_ex, p).ravel()
        results[name] = {
            "f1": round(f1_score(y_ex, p), 4),
            "auc": round(roc_auc_score(y_ex, proba), 4),
            "precision": round(precision_score(y_ex, p), 4),
            "recall": round(recall_score(y_ex, p), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        predictions[name] = (p, proba)

    with open("results/external_validation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/external_validation.json")

    cat_pred, cat_proba = predictions["CatBoost Hybrid"]
    errors = ex.copy()
    errors["pred"] = cat_pred
    errors["pred_proba"] = cat_proba.round(3)
    errors["correct"] = (cat_pred == y_ex).astype(int)
    err_rows = errors[errors["correct"] == 0][
        ["journal_name", "url", "label", "pred", "pred_proba"]
    ]
    err_rows.to_csv("results/error_analysis_external.csv", index=False)
    print(f"Saved results/error_analysis_external.csv ({len(err_rows)} errors)")


if __name__ == "__main__":
    main()
