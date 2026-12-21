# Predatory Journal Detection: Hybrid ML vs. Zero-Shot LLM

Code and data for the paper **"Research Ethics and Integrity in the Age of AI: The Risks of Relying on General-Purpose Language Models to Identify Predatory Journals"** (under revision at *Humanities and Social Sciences Communications*).

This repository contains the full dataset, trained features, model outputs, and evaluation code needed to reproduce every table and figure in the paper.

## What is in this repository

```
predatory-journal-detection/
├── data/
│   ├── raw/                                  (raw source lists from DOAJ, Beallslist, SPJ)
│   │   ├── final_safe_journals.xlsx
│   │   ├── risky_bealls_dataset.xlsx
│   │   └── The_Predatory_Journals_List_2025.xlsx
│   ├── features_v2.csv                       (4,347 journals × 23 features + labels)
│   ├── domain_age_cache.json                 (RDAP WHOIS cache)
│   └── external_test/
│       ├── external_test_raw.csv             (88 unseen journals, OOD test set)
│       ├── external_test_with_features.csv   (same 88 journals with features)
│       └── external_embeddings.npy           (DistilBERT embeddings for external set)
├── results/
│   ├── cv_results.csv                        (5-fold CV results, 11 models)
│   ├── ablation.csv                          (feature-group ablation)
│   ├── statistical_tests.csv                 (paired t-tests, Cohen's d)
│   ├── shap_tabular.csv                      (SHAP values for 23 features)
│   ├── calibration.json                      (ECE, Brier scores)
│   ├── threshold_tuning.json                 (precision/recall at thresholds)
│   ├── external_validation.json              (performance on 88 unseen journals)
│   ├── adversarial_robustness.json           (CatBoost Hybrid under 3 attacks)
│   ├── llm_baseline.json                     (Llama-3.3-70B zero-shot)
│   ├── llm_adversarial.json                  (Llama under the same 3 attacks)
│   ├── llm_predictions.csv                   (per-journal LLM predictions)
│   ├── selective_prediction.json             (hybrid routing pipeline)
│   ├── rule_based.json                       (rule-based baseline)
│   ├── error_analysis_external.csv           (6 errors on 88-journal set)
│   └── error_analysis_misclassified.csv      (misclassified journals in CV)
├── code/
│   ├── 01_build_dataset.py                   (scrape URLs, build the corpus)
│   ├── 02_extract_features.py                (compute the 23 features)
│   ├── 03_train_models.py                    (5-fold CV over 11 model configs)
│   ├── 04_external_validation.py             (evaluate on 88-journal OOD set)
│   ├── 05_adversarial.py                     (3 attack types on test journals)
│   ├── 06_calibration.py                     (ECE, Brier, threshold tuning)
│   ├── 07_llm_baseline.py                    (zero-shot Llama-3.3-70B via Groq)
│   └── 08_shap_analysis.py                   (SHAP for tabular features)
├── requirements.txt
└── README.md
```

## Dataset

### Training corpus (4,347 journals)

Built from three sources, labelled on existing community lists (not independent expert review).

| Source | Class | Count |
|---|---|---|
| DOAJ (Directory of Open Access Journals), STEM-filtered | Safe | 3,358 |
| Beallslist.net + Stop Predatory Journals | High Risk | 989 |
| **Total** | — | **4,347** |

Class ratio ≈ 3.4:1 (reflects realistic prevalence of legitimate vs. flagged journals, not forced balance).

### External test set (88 journals)

Completely disjoint from training data. Used to measure out-of-distribution generalisation.

| Source | Class | Count |
|---|---|---|
| OpenAlex (highly-cited non-DOAJ STEM journals: *Journal of Chemical Physics*, *Applied Physics Letters*, *Physical Review B*, etc.) | Safe | 46 |
| Beallslist.net (journals not in training set) | High Risk | 42 |
| **Total** | — | **88** |

## Features (23 engineered + 768 DistilBERT)

Each journal is represented by **23 structural features** (in `features_v2.csv`) plus **768-dim DistilBERT [CLS] embeddings** of the homepage text (frozen, not fine-tuned). The features are grouped as:

- **Domain (4)**: `domain_length`, `has_digits_in_domain`, `has_hyphens_in_domain`, `is_https`
- **Text size (2)**: `text_length`, `word_count`
- **Suspicious language (4)**: `suspicious_phrase_count`, `fake_index_claim_count`, `has_rapid_pub`, `has_guarantee`
- **Legitimacy signals (5)**: `legitimacy_phrase_count`, `mentions_doaj`, `mentions_scopus`, `mentions_wos`, `mentions_peer_review`, `mentions_ethics`
- **Pricing (3)**: `has_issn`, `mentions_apc`, `mentions_usd`
- **Contact + registration (5)**: `email_count`, `has_free_email`, `domain_age_days`, `has_whois`

Domain age is obtained from **rdap.org** (RDAP, the modern WHOIS replacement). Cached in `data/domain_age_cache.json`. Coverage: 61.4% (2,670 of 4,347 training domains).

## Headline results

- **LightGBM Hybrid** (BERT + 23 features): F1 = 0.888 ± 0.008, AUC = 0.983 on 5-fold CV
- **CatBoost Hybrid** on 88-journal external set: F1 = 0.932, AUC = 0.963
- **Llama-3.3-70B** (zero-shot via Groq): F1 = 0.949 on balanced n = 100, but F1 = 0.343 under realistic imbalance (n = 500), and only 26.8% accuracy retained under fake-legitimacy injection vs. 61.0% for our hybrid model
- Full CV results: `results/cv_results.csv` | Ablation: `results/ablation.csv` | Trade-off: Table 3 in paper

## How to reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Features are already computed; to re-train the models:
python code/03_train_models.py

# 3. To evaluate on the external set:
python code/04_external_validation.py

# 4. To run the adversarial attacks:
python code/05_adversarial.py
```

Full pipeline (scraping → features → models) takes ~4–6 hours on Colab with a T4 GPU. Pre-computed features and embeddings are included so you can skip straight to model training (~15 minutes without GPU).

## Hardware used

- Colab Pro with Tesla T4 GPU for DistilBERT feature extraction
- CPU-only for gradient boosting (LightGBM / XGBoost / CatBoost); each 5-fold CV run completes in under 2 minutes

## Known limitations

- **Labels** come from existing community lists (DOAJ for Safe, Beallslist.net / Stop Predatory Journals for High Risk). Results reflect agreement with those lists and are **not independent proof** that any single journal is predatory.
- **Beallslist.net has known critics**; some borderline cases may be mislabelled. A subset expert audit is in progress.
- **Scope is STEM only**; patterns in humanities / social sciences may differ.
- **DistilBERT is frozen, not fine-tuned** (compute budget constraint). A fine-tuned encoder might reach higher absolute F1, but we expect the hybrid-vs-LLM comparison to persist.

## Citation

If you use this repository, please cite:

```
[Citation will be filled in after acceptance]
```

## License

Code: MIT License. Data derived from public DOAJ and Beallslist.net lists; redistribution complies with their respective terms of use.

## Contact

For questions, email [correspondence email in paper].
