"""Save everything the app needs. The app only LOADS these files; it never trains.

artifacts/
  model.joblib           fitted Pipeline (imputer + XGBoost)
  explainer_data.joblib  LIME training sample + SHAP background (model space)
  metadata.json          features, threshold, metrics, UI schema, versions
  examples.json          a few real test applications for the app's "load example"
"""
import json
import platform
from datetime import datetime, timezone

import joblib
import lime
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost

from src.config import (ARTIFACTS, CATEGORICAL, CATEGORY_LABELS, DATA_URL, DISPLAY, DROPPED_AFTER_SELECTION,
                        DROPPED_AS_REDUNDANT, FEATURES, LEAKAGE_COLUMNS, NUMERIC, SEED)
from src.explain import DTI_LABELS

METRO_NAMES = {
    "38060": "Phoenix-Mesa-Chandler", "46060": "Tucson", "39150": "Prescott Valley-Prescott",
    "22380": "Flagstaff", "49740": "Yuma", "29420": "Lake Havasu City-Kingman",
    "43420": "Sierra Vista-Douglas", "99999": "Outside a metro area",
}
# Standard US (CRA) neighbourhood income bands: tract median income as % of metro median.
INCOME_BANDS = {"Low (< 50%)": (0, 50), "Moderate (50-80%)": (50, 80),
                "Middle (80-120%)": (80, 120), "Upper (>= 120%)": (120, 1e9)}


def ui_schema(X_train: pd.DataFrame, raw: pd.DataFrame, loan_amount: pd.Series) -> dict:
    def num(s):
        s = s.dropna()
        return {"min": float(s.min()), "max": float(s.max()), "p01": float(s.quantile(0.01)),
                "p99": float(s.quantile(0.99)), "median": float(s.median())}

    schema = {"numeric": {c: {"label": DISPLAY[c], **num(X_train[c])} for c in NUMERIC},
              "categorical": {}}
    schema["numeric"]["loan_amount"] = {"label": DISPLAY["loan_amount"], **num(loan_amount)}
    for c in CATEGORICAL:
        codes = sorted(int(v) for v in X_train[c].dropna().unique())
        schema["categorical"][c] = {"label": DISPLAY[c], "default": int(X_train[c].mode()[0]),
                                    "options": {str(k): CATEGORY_LABELS[c][k] for k in codes}}

    dti_codes = sorted(int(v) for v in X_train["debt_to_income_ratio"].dropna().unique())
    schema["dti_options"] = [{"value": v, "label": DTI_LABELS.get(v, f"{v}%")} for v in dti_codes]

    msa = raw.loc[X_train.index, ["derived_msa-md", "ffiec_msa_md_median_family_income"]]
    metros = []
    for code, g in msa.groupby("derived_msa-md"):
        income = pd.to_numeric(g["ffiec_msa_md_median_family_income"], errors="coerce").median()
        metros.append({"code": code, "name": METRO_NAMES.get(code, code), "n": int(len(g)),
                       "median_family_income": None if not income or np.isnan(income) else float(income)})
    schema["metros"] = sorted(metros, key=lambda m: -m["n"])

    tract = X_train["tract_to_msa_income_percentage"]
    schema["income_bands"] = [{"label": k, "value": float(tract[(tract >= lo) & (tract < hi)].median())}
                              for k, (lo, hi) in INCOME_BANDS.items()]
    return schema


def pick_examples(model, X_test, y_test, threshold, loan_amount):
    """Real test applications for the app's example buttons: complete records (no missing
    values), standard terms, ordinary loan/income sizes, an LTV consistent with loan / value,
    and predicted CORRECTLY by the model (model errors are analysed in the notebook instead).
    Each pick is random within its group."""
    p = pd.Series(model.predict_proba(X_test[FEATURES])[:, 1], index=X_test.index)
    loan = loan_amount.loc[X_test.index]
    clean_ltv = (X_test["loan_to_value_ratio"] - 100 * loan / X_test["property_value"]).abs() < 3
    ok = (X_test[FEATURES].notna().all(axis=1) & X_test["loan_term"].isin([180, 240, 300, 360])
          & loan.between(150_000, 700_000) & X_test["income"].between(40, 400) & clean_ltv)
    t = threshold
    groups = [
        ("Clear approval", (y_test == 0) & (p < 0.03)),
        ("Typical approval", (y_test == 0) & p.between(0.05, 0.12)),
        ("Borderline approval", (y_test == 0) & p.between(t - 0.10, t - 0.01)),
        ("Borderline denial", (y_test == 1) & p.between(t + 0.01, t + 0.15)),
        ("Clear denial (high DTI)", (y_test == 1) & (p > 0.8) & (X_test["debt_to_income_ratio"] >= 60)),
        ("Denial (manufactured home)", (y_test == 1) & (p > 0.5) & (X_test["construction_method"] == 2)),
    ]
    rows = []
    for title, mask in groups:
        idx = X_test.index[(mask & ok).values]
        if len(idx):
            pick = pd.Series(idx).sample(1, random_state=SEED).iloc[0]
            rows.append(X_test.loc[[pick]].assign(title=title, model_p_denied=float(p[pick])))
    return pd.concat(rows)


def save_artifacts(model, X_train, y_train, X_test, y_test, threshold, test_metrics, best_params, raw,
                   loan_amount, n_lime=5000, n_background=200, out=ARTIFACTS):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)
    Z = model.named_steps["prep"].transform(X_train[FEATURES])
    joblib.dump(model, out / "model.joblib")
    joblib.dump({"lime_training_data": Z[rng.choice(len(Z), n_lime, replace=False)],
                 "shap_background": Z[rng.choice(len(Z), n_background, replace=False)]},
                out / "explainer_data.joblib")

    ex = pick_examples(model, X_test, y_test, threshold, loan_amount)
    ex = ex.assign(loan_amount=loan_amount.loc[ex.index], actual=y_test.loc[ex.index].map({0: "approved", 1: "denied"}))
    ex.to_json(out / "examples.json", orient="records", indent=1)

    meta = {
        "model_name": "xgboost", "best_params": best_params, "threshold": float(threshold),
        "positive_class": "denied", "features": FEATURES, "numeric": NUMERIC, "categorical": CATEGORICAL,
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "train_size": int(len(X_train)), "test_size": int(len(X_test)),
        "train_denial_rate": float(y_train.mean()),
        "ui": ui_schema(X_train, raw, loan_amount.loc[X_train.index]),
        "data_source": DATA_URL,
        "dropped": {"leakage": LEAKAGE_COLUMNS, "low_importance": DROPPED_AFTER_SELECTION,
                    "redundant": DROPPED_AS_REDUNDANT},
        "explainers": {"shap": "TreeExplainer, interventional, model_output=probability, "
                               f"{n_background} background rows",
                       "lime": f"LimeTabularExplainer, quartile discretisation, {n_lime} training rows"},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "shap": shap.__version__,
                     "lime": getattr(lime, "__version__", "0.2.0.1"),
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta
