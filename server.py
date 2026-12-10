"""Mortgage Decision Explainer: web server.

Serves the single-page UI (static/) and a small JSON API. It loads the saved
artifacts once at start-up and NEVER trains.

Run locally:  uv run uvicorn server:app --reload      ->  http://127.0.0.1:8000
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import DISPLAY as _DISPLAY, SEED
from src.explain import LIMITATIONS, LoanExplainer, format_value, reasons

# UI labels without the units used on chart axes: "Property value ($)" -> "Property value"
DISPLAY = {k: re.sub(r"\s*\((\$|%|\$k|x|months|yrs)\)", "", v) for k, v in _DISPLAY.items()}

ROOT = Path(__file__).parent
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))

explainer = LoanExplainer.load(ARTIFACTS)
META = json.loads((ARTIFACTS / "metadata.json").read_text())
EXAMPLES = json.loads((ARTIFACTS / "examples.json").read_text())
UI = META["ui"]
NUM, CAT = UI["numeric"], UI["categorical"]
METROS = {m["name"]: m["median_family_income"] for m in UI["metros"]}
BANDS = {b["label"]: b["value"] for b in UI["income_bands"]}
BAND_RANGES = {"Low (< 50%)": (0, 50), "Moderate (50-80%)": (50, 80),
               "Middle (80-120%)": (80, 120), "Upper (>= 120%)": (120, math.inf)}
DTI_VALUES = [o["value"] for o in UI["dti_options"]]

def tidy_rule(rule: str) -> str:
    """LIME's raw rule text -> readable: '<=' -> '≤', '77.00' -> '77', 'a=b' -> 'a = b'."""
    rule = re.sub(r"(\d+)\.00\b", r"\1", rule)
    rule = re.sub(r"(\d+\.\d)0\b", r"\1", rule)
    rule = rule.replace("<=", "≤").replace(">=", "≥")
    return re.sub(r"(?<=[^<>≤≥ ])=(?=[^ ])", " = ", rule)


app = FastAPI(title="Mortgage Decision Explainer", docs_url="/api/docs")


class Application(BaseModel):
    loan_amount: float
    property_value: float
    income: float                      # annual income in US dollars (the model uses $ thousands)
    debt_to_income_ratio: float
    loan_term: float
    metro: str
    neighborhood: str
    ltv_override: float | None = None  # e.g. second mortgages, where HMDA's LTV includes the first loan
    loan_type: int
    lien_status: int
    occupancy_type: int
    construction_method: int
    open_end_line_of_credit: int
    business_or_commercial_purpose: int
    interest_only_payment: int
    adjustable_rate: int
    submission_of_application: int
    aus: int
    credit_score_model: int
    has_co_applicant: int
    seed: int = SEED


# ---------------------------------------------------------------------------
# Validation: hard errors block the prediction, warnings flag unusual inputs
# ---------------------------------------------------------------------------
def validate(a: Application):
    errors, warnings = {}, []
    if not 1_000 <= a.loan_amount <= 100_000_000:
        errors["loan_amount"] = "Enter a loan amount between $1,000 and $100,000,000."
    if not 1_000 <= a.property_value <= 500_000_000:
        errors["property_value"] = "Enter a property value between $1,000 and $500,000,000."
    if not 0 <= a.income <= 100_000_000:
        errors["income"] = "Enter an annual income between $0 and $100,000,000."
    if not 1 <= a.loan_term <= 480:
        errors["loan_term"] = "The loan term must be between 1 and 480 months."
    if a.debt_to_income_ratio not in DTI_VALUES:
        errors["debt_to_income_ratio"] = "Choose a debt-to-income value from the scale."
    if a.metro not in METROS:
        errors["metro"] = "Choose a metro area from the list."
    if a.neighborhood not in BANDS:
        errors["neighborhood"] = "Choose a neighbourhood income level."
    for f in CAT:
        if str(getattr(a, f)) not in CAT[f]["options"]:
            errors[f] = f"Invalid value for {CAT[f]['label'].lower()}."
    if a.ltv_override is not None and not 0.5 <= a.ltv_override <= 200:
        errors["ltv_override"] = "Loan-to-value must be between 0.5% and 200%."
    if errors:
        return errors, warnings, None

    ltv = a.ltv_override if a.ltv_override is not None else 100 * a.loan_amount / a.property_value
    if ltv > 200:
        errors["loan_amount"] = f"The loan is {ltv:.0f}% of the property value; it cannot exceed 200%."
        return errors, warnings, None

    checks = [("loan_amount", "Loan amount", a.loan_amount, "${:,.0f}"),
              ("property_value", "Property value", a.property_value, "${:,.0f}"),
              ("income", "Income", a.income / 1000, "${:,.0f}k"),
              ("loan_to_value_ratio", "Loan-to-value", ltv, "{:.1f}%"),
              ("loan_term", "Loan term", a.loan_term, "{:.0f} months")]
    for f, label, v, fmt in checks:
        lo, hi = NUM[f]["p01"], NUM[f]["p99"]
        if v < lo or v > hi:
            warnings.append(f"{label} ({fmt.format(v)}) is outside the range of 98% of training applications "
                            f"({fmt.format(lo)} to {fmt.format(hi)}), so this prediction is less reliable.")
    return errors, warnings, ltv


def to_row(a: Application, ltv: float) -> pd.DataFrame:
    metro_income = METROS[a.metro]
    row = {
        "property_value": a.property_value, "income": a.income / 1000, "loan_to_value_ratio": ltv,
        "debt_to_income_ratio": a.debt_to_income_ratio, "loan_term": a.loan_term,
        "tract_to_msa_income_percentage": BANDS[a.neighborhood],
        "ffiec_msa_md_median_family_income": np.nan if metro_income is None else metro_income,
        **{f: float(getattr(a, f)) for f in CAT},
    }
    return pd.DataFrame([row])[META["features"]].astype(float)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def example_for_ui(ex: dict) -> dict:
    def band(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "Middle (80-120%)"
        return next(k for k, (lo, hi) in BAND_RANGES.items() if lo <= v < hi)

    metro = min(METROS, key=lambda m: abs((METROS[m] or 0) - (ex["ffiec_msa_md_median_family_income"] or 0)))
    ltv = ex.get("loan_to_value_ratio")
    return {
        "title": ex.get("title", f"Actually {ex['actual']}"), "actual": ex["actual"],
        "values": {
            "loan_amount": ex["loan_amount"], "property_value": ex["property_value"],
            "income": (ex["income"] or 0) * 1000, "loan_term": ex["loan_term"],
            "debt_to_income_ratio": min(DTI_VALUES, key=lambda d: abs(d - (ex["debt_to_income_ratio"] or 40))),
            "metro": metro, "neighborhood": band(ex["tract_to_msa_income_percentage"]),
            "ltv_override": None if ltv is None else round(ltv, 2),
            **{f: int(ex[f]) for f in CAT},
        },
    }


@app.get("/api/meta")
def meta():
    m = META["test_metrics"]
    return {
        "fields": {
            "categorical": {f: {"label": CAT[f]["label"], "options": CAT[f]["options"], "default": CAT[f]["default"]}
                            for f in CAT},
            "dti_options": UI["dti_options"], "metros": list(METROS), "neighborhoods": list(BANDS),
        },
        "examples": [example_for_ui(e) for e in EXAMPLES],
        "model": {
            "name": "XGBoost", "n_features": len(META["features"]), "threshold": META["threshold"],
            "train_size": META["train_size"], "test_size": META["test_size"],
            "denial_rate": META["train_denial_rate"], "trained_at": META["trained_at"][:10],
            "metrics": {k: m[k] for k in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]},
            "explainers": META["explainers"], "versions": META["versions"],
        },
        "limitations": LIMITATIONS,
    }


@app.post("/api/explain")
def explain(a: Application):
    errors, warnings, ltv = validate(a)
    if errors:
        return JSONResponse(status_code=422, content={"errors": errors})
    x = to_row(a, ltv)
    r = explainer.explain(x, seed=a.seed)
    shap_vals, lime_w, ag = r["shap"]["values"], r["lime"]["weights"], r["agreement"]
    sign = lambda v: "raises" if v > 0 else "lowers"
    return {
        "prediction": {"p_denied": r["proba_denied"], "p_approved": 1 - r["proba_denied"],
                       "label": r["predicted_label"], "threshold": r["threshold"],
                       "base_rate": r["shap"]["base_value"]},
        "reasons": {k: [{**i, "label": DISPLAY[i["feature"]]} for i in v] for k, v in reasons(r).items()},
        "ltv_used": ltv,
        "inputs": [{"label": DISPLAY[f], "value": format_value(f, x[f].iloc[0])} for f in META["features"]],
        "shap": {**{k: r["shap"][k] for k in ["base_value", "reconstructed", "model_output", "abs_error", "scale"]},
                 "contributions": sorted([{"feature": f, "label": DISPLAY[f], "value": format_value(f, r["values"][f]),
                                           "phi": v} for f, v in shap_vals.items()], key=lambda d: -abs(d["phi"]))},
        "lime": {**{k: r["lime"][k] for k in ["fidelity_r2", "surrogate_prediction", "model_prediction", "intercept",
                                               "kernel_width", "num_samples", "num_features", "seed"]},
                 "rules": [{"feature": f, "label": DISPLAY[f], "rule": tidy_rule(rule), "weight": w}
                           for f, (rule, w) in zip(lime_w, r["lime"]["rules"])]},
        "agreement": {
            "top3_agreement": ag["top3_agreement"], "directional_agreement": ag["directional_agreement"],
            "top_shap": [{"label": DISPLAY[f], "direction": sign(shap_vals[f]), "shared": f in ag["shared"]}
                         for f in ag["top_shap"]],
            "top_lime": [{"label": DISPLAY[f], "direction": sign(lime_w[f]), "shared": f in ag["shared"]}
                         for f in ag["top_lime"]],
            "shared": [{"label": DISPLAY[f], "shap": sign(shap_vals[f]), "lime": sign(lime_w[f])} for f in ag["shared"]],
            "compare": [{"label": DISPLAY[f], "shap": shap_vals[f], "lime": lime_w.get(f, 0.0)}
                        for f in sorted(set(sorted(shap_vals, key=lambda f: -abs(shap_vals[f]))[:8]) | set(lime_w),
                                        key=lambda f: -abs(shap_vals[f]))],
        },
        "warnings": warnings,
    }


@app.get("/healthz")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
