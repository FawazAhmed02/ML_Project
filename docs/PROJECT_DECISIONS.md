# Project Decisions: What We Chose and Why

**Task:** predict whether a home-loan application will be **denied**, and explain *why* with LIME and SHAP.
Every number here comes from `notebooks/hmda_explainable_ml.ipynb` (executed) and `experiments/`.

---

## 1. Dataset

| Item | Value |
|---|---|
| Source | **HMDA** (Home Mortgage Disclosure Act) public data, US CFPB. Every US lender must report every mortgage application |
| Slice | Arizona, 2025, home-purchase loans, outcome approved or denied |
| Size | **106,720** applications (89% approved, 11% denied) · 99 raw columns → **19 features** |
| Download | Free API, no login; done by code (`src/data.py`) |

| Why this dataset | |
|---|---|
| Explanations matter in law | US lenders must tell denied applicants the main reasons, which is what LIME/SHAP produce |
| Rarely used by students | Unlike Adult, Titanic, Taiwan credit, Bank Marketing |
| Meets the PDF | ≥ 25,000 rows ✅ · > 15 useful features ✅ (19) |
| Unique bonus | It records the lender's **real denial reason**, so we can check the explanations against reality |

---

## 2. Columns: 99 → 26 → 21 → 19

| Removed | Why |
|---|---|
| Race, ethnicity, sex, age | Illegal in US lending, and unfair |
| Interest rate, fees, denial reasons | **Leakage:** only exist *after* the decision (100% missing for denied applications) |
| `preapproval`, `initially_payable…`, `hoepa_status` | **Hidden leakage traps:** one value reveals the outcome (0% / 100% / 49% denied) |
| Lender ID, county, tract code, `derived_*` | IDs and duplicates (excluded by the PDF) |
| **26 → 21:** 2 tract statistics, balloon payment, dwelling units, conforming flag | **Permutation importance** ≈ 0 (or unknowable for a user) |
| **21 → 19:** loan/income, loan amount | **Formula copies:** loan/income = loan ÷ income; loan amount ≈ LTV × property value. Removing both: −0.001 PR-AUC (noise) |

**Kept on purpose (tested):**

| Test (5-fold CV, paired) | PR-AUC change | Meaning |
|---|---|---|
| Drop **LTV** instead of loan amount | **−0.0095** | LTV is needed: trees cannot divide, so the ratio must be given |
| Drop **income** | **−0.0127** | Income is needed; it only *looked* redundant because loan/income copied it |
| Drop business purpose too | 0.000 | Not a formula copy and different in meaning from occupancy, so kept |

The app still asks for **loan amount**, to calculate LTV.

---

## 3. Rows: 106,720 is enough

| Training rows | 5,691 | 14,229 | 28,458 | 42,687 | 56,917 |
|---|---|---|---|---|---|
| Validation PR-AUC | 0.610 | 0.641 | 0.664 | 0.676 | 0.682 |
| Gain | – | +0.032 | +0.023 | +0.012 | +0.007 |

The curve flattens. More data would add about +0.01; the limit is **missing information** (section 5), not size.

---

## 4. Models (PDF: 1 interpretable baseline + ≥ 2 black boxes; we have 4)

| Model | Role | 5-fold CV PR-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|
| Logistic regression | Interpretable baseline | 0.463 | 0.470 | 0.786 |
| Random forest | Black box | 0.679 | 0.689 | 0.868 |
| **XGBoost** | **Black box, deployed** | **0.684** | **0.692** | **0.869** |
| FT-Transformer (deep learning) | Black box, extra | holdout 0.669 | 0.674 | 0.863 |

- **Chosen by validation, not test.** XGBoost is best on CV and on the shared holdout; the test set agrees.
- **Why not transformers?** We trained one (a pilot, then a 5-config search). It came close but stayed behind, as the literature predicts: Grinsztajn et al., NeurIPS 2022; Shwartz-Ziv & Armon, 2022; McElfresh et al., NeurIPS 2023; Gorishniy et al., NeurIPS 2021. Trees also give **exact SHAP** (Lundberg et al., 2020).
- **Accuracy vs interpretability:** +0.22 PR-AUC over logistic regression (precision 47% → 75%), so the black box is worth it.

---

## 5. Is the model good? Yes

| Score (test) | XGBoost | Random guess | Meaning |
|---|---|---|---|
| ROC-AUC | **0.869** | 0.50 | Ranks denied above approved |
| PR-AUC | **0.692** | 0.11 | Strict score for rare events (about 6× random) |
| Precision | **75%** | – | Flagged denials that really were denied |
| Recall | **56%** | – | Real denials caught |
| Calibration | Brier 0.054 | – | Predicted probabilities match reality (≤ 2.8 points off) |

**Why it can't go much higher:** only **51%** of denials have a reason the data can see. DTI (38%) and collateral (13.5%) are visible; credit history (16%), incomplete applications (9%), unverifiable information (7%) and similar are not.

---

## 6. Explanations

| Design choice | Why |
|---|---|
| Both explain **P(denied), probability scale** | The PDF requires the same output; users understand probability |
| Explanations on the **original 19 features** | The tree pipeline only imputes (one-to-one), with no one-hot encoding |
| SHAP: interventional TreeSHAP | Exact: reconstruction error ≤ 5·10⁻⁷ |
| LIME: kernel width **0.75** (default 3.27) | Chosen by a study on training data: highest fidelity, and agreement 0.30 → 0.48 |

**Evaluation on 50 test applications** (stratified random; a plain random draw happened to contain 0 denials):

| LIME fidelity R² | SHAP error | Top-3 agreement | Direction agreement |
|---|---|---|---|
| mean 0.13 | ~10⁻⁷ | mean 0.55 | 97% |

- **LIME fidelity is low by nature here:** XGBoost uses feature interactions, and LIME samples features independently and fits a straight line. This is a known limitation, reported honestly; the app labels LIME as indicative and SHAP as exact.
- **Seed stability:** the top feature is identical across 5 seeds; ranks 2–3 rotate among features with similar weights; directions are stable.
- **Bonus:** when the lender's real reason was DTI, SHAP ranks DTI #1 in **83%** of cases (91% in the top 3).

---

## 7. App and deployment

| Item | Choice |
|---|---|
| UI | Custom web page (HTML/CSS/JS) + FastAPI. Streamlit is only an *example* in the PDF |
| Hosting | Hugging Face Spaces (free, Docker) |
| MLOps | Notebook trains and saves artifacts; the server only loads them (**never retrains**); `uv.lock` pins every version |
| Examples | 6 real test applications that the model predicts correctly (approved, borderline, denied) |

---

## 8. Viva cheat sheet

| Question | Short answer |
|---|---|
| Why this dataset? | Real lending data where explanations are legally required; rarely used; meets the size rules |
| What is leakage, and where was it? | Info only known after the answer: interest rate, fees, denial reasons, plus 3 hidden traps |
| Why 19 features? | Removed unimportant columns (permutation importance) and formula copies (joint ablation); no accuracy lost |
| Why is 0.69 PR-AUC fine? | Random is 0.11; ROC-AUC is 0.87; half of denials have causes not in the data |
| Why XGBoost, not a transformer? | Best on validation, well calibrated, exact SHAP; we tested an FT-Transformer and it was behind |
| Why is LIME fidelity low? | Interactions + independent sampling + linear surrogate; SHAP is exact, so it is the reference |
| Do LIME and SHAP agree? | On direction almost always (97%); on the exact top-3 about half the time |
| Does the app retrain? | No. It loads `artifacts/` saved by the notebook |
