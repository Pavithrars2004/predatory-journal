import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

RNG = 42
N_SPLITS = 5
FEATURE_COLS = [
    "domain_length", "has_digits_in_domain", "has_hyphens_in_domain", "is_https",
    "text_length", "word_count",
    "suspicious_phrase_count", "fake_index_claim_count", "has_rapid_pub", "has_guarantee",
    "legitimacy_phrase_count", "mentions_doaj", "mentions_scopus", "mentions_wos",
    "mentions_peer_review", "mentions_ethics",
    "has_issn", "mentions_apc", "mentions_usd",
    "email_count", "has_free_email", "domain_age_days", "has_whois",
]


def load_data():
    df = pd.read_csv("data/features_v2.csv")
    df["domain_age_days"] = df["domain_age_days"].fillna(df["domain_age_days"].median())
    y = (df["label"] == "High Risk").astype(int).values
    X_tab = df[FEATURE_COLS].values
    emb = np.load("data/cached_embeddings/all_frozen_embeddings.npy")
    assert emb.shape[0] == len(df), "Embedding row count mismatch"
    X_hyb = np.hstack([X_tab, emb])
    return X_tab, X_hyb, y, df


def rule_based_predict(X_tab):
    susp = X_tab[:, FEATURE_COLS.index("suspicious_phrase_count")]
    fake = X_tab[:, FEATURE_COLS.index("fake_index_claim_count")]
    return ((susp >= 2) | (fake >= 1)).astype(int)


def cv_eval(X, y, make_model, needs_scale=False):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RNG)
    f1s, aucs, precs, recs = [], [], [], []
    oof_prob = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        if needs_scale:
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        m = make_model()
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        f1s.append(f1_score(yte, p))
        precs.append(precision_score(yte, p))
        recs.append(recall_score(yte, p))
        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(Xte)[:, 1]
            aucs.append(roc_auc_score(yte, proba))
            oof_prob[te] = proba
        else:
            aucs.append(float("nan"))
    return dict(f1=np.mean(f1s), f1_std=np.std(f1s),
                auc=np.mean(aucs), auc_std=np.std(aucs),
                precision=np.mean(precs), recall=np.mean(recs),
                f1_per_fold=f1s), oof_prob


def main():
    print("Loading data...")
    X_tab, X_hyb, y, _ = load_data()
    print(f"  {len(y)} samples, {X_tab.shape[1]} tabular, {X_hyb.shape[1]} hybrid")

    models = [
        ("Rule-based", "tab", lambda: None, False, True),
        ("Logistic Regression (23f)", "tab", lambda: LogisticRegression(max_iter=1000, random_state=RNG), True, False),
        ("Random Forest (23f)", "tab", lambda: RandomForestClassifier(n_estimators=300, random_state=RNG), False, False),
        ("SVM-RBF (23f)", "tab", lambda: SVC(probability=True, random_state=RNG), True, False),
        ("LightGBM (23f)", "tab", lambda: lgb.LGBMClassifier(random_state=RNG, verbose=-1), False, False),
        ("XGBoost (23f)", "tab", lambda: xgb.XGBClassifier(random_state=RNG, verbosity=0, use_label_encoder=False, eval_metric="logloss"), False, False),
        ("CatBoost (23f)", "tab", lambda: CatBoostClassifier(random_seed=RNG, verbose=0), False, False),
        ("LightGBM Hybrid", "hyb", lambda: lgb.LGBMClassifier(random_state=RNG, verbose=-1), False, False),
        ("XGBoost Hybrid", "hyb", lambda: xgb.XGBClassifier(random_state=RNG, verbosity=0, use_label_encoder=False, eval_metric="logloss"), False, False),
        ("CatBoost Hybrid", "hyb", lambda: CatBoostClassifier(random_seed=RNG, verbose=0), False, False),
        ("MLP Hybrid", "hyb", lambda: MLPClassifier(hidden_layer_sizes=(256, 64), max_iter=300, random_state=RNG), True, False),
    ]

    os.makedirs("results", exist_ok=True)
    rows = []
    per_fold = {}
    lgb_hybrid_oof = None
    for name, X_key, maker, scale, is_rule in models:
        print(f"CV: {name}")
        X = X_tab if X_key == "tab" else X_hyb
        if is_rule:
            p = rule_based_predict(X_tab)
            r = dict(
                f1=f1_score(y, p), f1_std=0.0,
                auc=float("nan"), auc_std=float("nan"),
                precision=precision_score(y, p),
                recall=recall_score(y, p),
                f1_per_fold=[f1_score(y, p)] * N_SPLITS,
            )
            oof = None
        else:
            r, oof = cv_eval(X, y, maker, needs_scale=scale)
        if name == "LightGBM Hybrid":
            lgb_hybrid_oof = oof
        per_fold[name] = r["f1_per_fold"]
        rows.append({
            "model": name, "features": X_key,
            "f1_mean": round(r["f1"], 4), "f1_std": round(r["f1_std"], 4),
            "auc_mean": round(r["auc"], 4), "auc_std": round(r["auc_std"], 4),
            "precision": round(r["precision"], 4),
            "recall": round(r["recall"], 4),
        })

    pd.DataFrame(rows).to_csv("results/cv_results.csv", index=False)
    print("Saved results/cv_results.csv")

    base = np.array(per_fold["LightGBM Hybrid"])
    stat_rows = []
    for name, f1s in per_fold.items():
        if name == "LightGBM Hybrid":
            continue
        t, p = stats.ttest_rel(base, f1s)
        pooled = np.sqrt((np.var(base) + np.var(f1s)) / 2)
        d = (np.mean(base) - np.mean(f1s)) / (pooled + 1e-9)
        stat_rows.append({"comparison": f"LGBM Hybrid vs {name}",
                          "t": round(t, 3), "p_value": round(p, 4), "cohens_d": round(d, 3)})
    pd.DataFrame(stat_rows).to_csv("results/statistical_tests.csv", index=False)
    print("Saved results/statistical_tests.csv")

    if lgb_hybrid_oof is not None:
        np.save("results/oof_probs_lgbm.npy", lgb_hybrid_oof)
        np.save("results/oof_y.npy", y)

    groups = {
        "no_domain": [0, 1, 2, 3],
        "no_text": [4, 5],
        "no_suspicious": [6, 7, 8, 9],
        "no_legitimacy": [10, 11, 12, 13, 14, 15],
        "no_pricing": [16, 17, 18],
        "no_contact": [19, 20, 21, 22],
        "tabular_only": list(range(23, X_hyb.shape[1])),
        "embeddings_only": list(range(0, 23)),
    }
    ab_rows = []
    for label, drop_idx in groups.items():
        keep = [i for i in range(X_hyb.shape[1]) if i not in drop_idx]
        X_ab = X_hyb[:, keep]
        r, _ = cv_eval(X_ab, y, lambda: lgb.LGBMClassifier(random_state=RNG, verbose=-1))
        ab_rows.append({"ablation": label, "n_features_kept": len(keep),
                        "f1_mean": round(r["f1"], 4), "auc_mean": round(r["auc"], 4)})
    pd.DataFrame(ab_rows).to_csv("results/ablation.csv", index=False)
    print("Saved results/ablation.csv")


if __name__ == "__main__":
    main()
