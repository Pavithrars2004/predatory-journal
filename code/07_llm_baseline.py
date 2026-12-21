import os
import json
import time
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from groq import Groq
from tqdm import tqdm

MODEL = "llama-3.3-70b-versatile"
PROMPT_TEMPLATE = """You are an expert on scholarly publishing. Classify whether the following journal is predatory based on its name, URL, and homepage text.

Journal name: {name}
URL: {url}
Homepage text (first 800 chars): {text}

Reply only with YES (predatory) or NO (legitimate)."""


def ask_llm(client, name, url, text):
    msg = PROMPT_TEMPLATE.format(name=name, url=url, text=(text or "")[:800])
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": msg}],
                temperature=0.0, max_tokens=5,
            )
            reply = r.choices[0].message.content.strip().upper()
            if reply.startswith("YES"):
                return 1
            if reply.startswith("NO"):
                return 0
            return -1
        except Exception as e:
            print(f"  retry: {e}")
            time.sleep(5)
    return -1


def evaluate(client, df):
    preds = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        p = ask_llm(client, row.get("journal_name", ""), row["url"], row.get("text", ""))
        preds.append(p)
    df = df.copy()
    df["llm_pred"] = preds
    df = df[df["llm_pred"] != -1]
    y = (df["label"] == "High Risk").astype(int).values
    p = df["llm_pred"].values
    return {
        "n": len(df),
        "f1": round(f1_score(y, p), 4),
        "accuracy": round(accuracy_score(y, p), 4),
        "precision": round(precision_score(y, p), 4),
        "recall": round(recall_score(y, p), 4),
    }, df


def main():
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    tr = pd.read_csv("data/final_dataset_v2.csv")

    bal = pd.concat([
        tr[tr["label"] == "Safe"].sample(50, random_state=42),
        tr[tr["label"] == "High Risk"].sample(50, random_state=42),
    ])
    r_bal, df_bal = evaluate(client, bal)

    rel = pd.concat([
        tr[tr["label"] == "Safe"].sample(386, random_state=42),
        tr[tr["label"] == "High Risk"].sample(114, random_state=42),
    ])
    r_rel, df_rel = evaluate(client, rel)

    ext = pd.read_csv("data/external_test/external_test_raw.csv")
    r_ext, df_ext = evaluate(client, ext)

    results = {
        "model": MODEL,
        "balanced_n100": r_bal,
        "realistic_n500": r_rel,
        "external_n88": r_ext,
    }
    with open("results/llm_baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/llm_baseline.json")

    all_df = pd.concat([
        df_bal.assign(setting="balanced_n100"),
        df_rel.assign(setting="realistic_n500"),
        df_ext.assign(setting="external_n88"),
    ])
    all_df[["setting", "journal_name", "url", "label", "llm_pred"]].to_csv(
        "results/llm_predictions.csv", index=False
    )
    print("Saved results/llm_predictions.csv")


if __name__ == "__main__":
    main()
