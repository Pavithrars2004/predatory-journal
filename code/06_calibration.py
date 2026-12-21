import json
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.calibration import calibration_curve


def expected_calibration_error(y, p, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc = (y[mask] == 1).mean()
        conf = p[mask].mean()
        ece += (mask.sum() / len(y)) * abs(acc - conf)
    return ece


def main():
    p = np.load("results/oof_probs_lgbm.npy")
    y = np.load("results/oof_y.npy")

    cal = {
        "ece_pre_calibration": round(expected_calibration_error(y, p), 4),
        "brier_pre_calibration": round(brier_score_loss(y, p), 4),
    }
    from sklearn.linear_model import LogisticRegression
    cal_model = LogisticRegression().fit(p.reshape(-1, 1), y)
    p_cal = cal_model.predict_proba(p.reshape(-1, 1))[:, 1]
    cal["ece_post_calibration"] = round(expected_calibration_error(y, p_cal), 4)
    cal["brier_post_calibration"] = round(brier_score_loss(y, p_cal), 4)
    with open("results/calibration.json", "w") as f:
        json.dump(cal, f, indent=2)
    print("Saved results/calibration.json")

    rows = []
    for t in [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:
        pr = (p >= t).astype(int)
        rows.append({
            "threshold": t,
            "f1": round(f1_score(y, pr), 4),
            "precision": round(precision_score(y, pr), 4),
            "recall": round(recall_score(y, pr), 4),
        })
    with open("results/threshold_tuning.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("Saved results/threshold_tuning.json")

    rows = []
    for margin in [0.00, 0.10, 0.20, 0.30]:
        conf = np.maximum(p, 1 - p)
        mask = conf >= (0.5 + margin)
        if mask.sum() == 0:
            continue
        pred_sel = (p[mask] >= 0.5).astype(int)
        rows.append({
            "confidence_margin": margin,
            "coverage": round(mask.mean(), 4),
            "accuracy_on_covered": round((pred_sel == y[mask]).mean(), 4),
        })
    with open("results/selective_prediction.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("Saved results/selective_prediction.json")

    from pathlib import Path
    cv = pd.read_csv("results/cv_results.csv")
    rb = cv[cv["model"] == "Rule-based"].iloc[0].to_dict()
    with open("results/rule_based.json", "w") as f:
        json.dump({k: rb[k] for k in ["f1_mean", "precision", "recall"]}, f, indent=2)
    print("Saved results/rule_based.json")


if __name__ == "__main__":
    main()
