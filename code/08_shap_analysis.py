import numpy as np
import pandas as pd
import shap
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
    df = pd.read_csv("data/features_v2.csv")
    df["domain_age_days"] = df["domain_age_days"].fillna(df["domain_age_days"].median())
    X = df[FEATURE_COLS].values
    y = (df["label"] == "High Risk").astype(int).values

    model = lgb.LGBMClassifier(random_state=42, verbose=-1)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]

    mean_abs = np.abs(sv).mean(axis=0)
    rows = sorted(zip(FEATURE_COLS, mean_abs), key=lambda x: -x[1])
    out = pd.DataFrame(rows, columns=["feature", "mean_abs_shap"])
    out.to_csv("results/shap_tabular.csv", index=False)
    print("Saved results/shap_tabular.csv")


if __name__ == "__main__":
    main()
