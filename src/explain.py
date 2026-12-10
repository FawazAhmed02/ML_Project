"""LIME + SHAP explanations for one loan application, plus diagnostics,
agreement metrics and a plain-language summary. Used by the notebook AND the
app, so both report exactly the same numbers.

Both methods explain the SAME output: P(denied) on the probability scale, in
the space of the 19 original input features (the tree pipeline only imputes,
which is one-to-one, so column j is always feature j).
"""
import json

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.config import ARTIFACTS, CATEGORY_LABELS, DISPLAY, SEED

# LIME kernel width: chosen by the configuration study in the notebook (section 14.1):
# highest mean fidelity on training applications (default 0.75*sqrt(19) = 3.27 was worse).
LIME_KERNEL_WIDTH = 0.75
LIME_NUM_SAMPLES = 5000
LIME_NUM_FEATURES = 10

DTI_LABELS = {15: "<20%", 25: "20-30%", 33: "30-36%", 55: "50-60%", 65: ">60%"}
LIMITATIONS = [
    "These explanations describe how **the model** reasons, not how a bank actually decided.",
    "They show association, not cause: changing one value will not necessarily change a real decision.",
    "The model cannot see credit score, credit history, savings or documents, which are common reasons for denial.",
    "LIME is based on random sampling, so its numbers can shift slightly between runs; SHAP values here are exact.",
    "Educational project, not financial advice.",
]


def format_value(feature: str, value) -> str:
    """Human-readable value of one feature (for plots and text)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "missing"
    if feature in CATEGORY_LABELS:
        return CATEGORY_LABELS[feature].get(int(round(value)), str(value))
    if feature == "debt_to_income_ratio":
        return DTI_LABELS.get(int(round(value)), f"{value:.0f}%")
    if feature == "income":
        return f"${value:,.0f}k"
    if feature in ("property_value", "loan_amount", "ffiec_msa_md_median_family_income"):
        return f"${value:,.0f}"
    if feature == "loan_to_value_ratio":
        return f"{value:.1f}%"
    if feature == "tract_to_msa_income_percentage":
        return f"{value:.0f}% of metro"
    if feature == "loan_term":
        return f"{value:.0f} months"
    return f"{value:g}"


class LoanExplainer:
    def __init__(self, model, lime_data, shap_background, features, categorical, threshold):
        self.model = model
        self.prep = model.named_steps["prep"]
        self.clf = model.named_steps["model"]
        self.features = list(features)
        self.cat_idx = [self.features.index(c) for c in categorical]
        self.lime_data = lime_data
        self.threshold = threshold
        self.names = [DISPLAY[f] for f in self.features]
        # LIME wants, for each categorical column, a list indexed by the code.
        self.cat_names = {}
        for i in self.cat_idx:
            labels = CATEGORY_LABELS[self.features[i]]
            self.cat_names[i] = [labels.get(k, str(k)) for k in range(max(labels) + 1)]
        # Interventional TreeSHAP on the probability output: exact, additive in
        # probability units, same quantity LIME explains.
        masker = shap.maskers.Independent(shap_background, max_samples=len(shap_background))
        self.shap_explainer = shap.TreeExplainer(
            self.clf, data=masker, feature_perturbation="interventional", model_output="probability")
        self.base_value = float(np.ravel(self.shap_explainer.expected_value)[-1])

    @classmethod
    def load(cls, artifacts=ARTIFACTS):
        meta = json.loads((artifacts / "metadata.json").read_text())
        data = joblib.load(artifacts / "explainer_data.joblib")
        return cls(joblib.load(artifacts / "model.joblib"), data["lime_training_data"],
                   data["shap_background"], meta["features"], meta["categorical"], meta["threshold"])

    # ------------------------------------------------------------------
    def to_model_space(self, X: pd.DataFrame) -> np.ndarray:
        return self.prep.transform(X[self.features])

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        """Black-box probabilities for rows already in model space."""
        return self.clf.predict_proba(Z)

    def shap_values(self, Z: np.ndarray, chunk: int = 50) -> np.ndarray:
        """SHAP values (probability scale) for many rows, in chunks (no progress-bar spam)."""
        return np.vstack([np.asarray(self.shap_explainer.shap_values(Z[i:i + chunk]))
                          for i in range(0, len(Z), chunk)])

    def lime_explainer(self, seed: int, kernel_width: float = LIME_KERNEL_WIDTH) -> LimeTabularExplainer:
        return LimeTabularExplainer(
            self.lime_data, mode="classification", feature_names=self.names,
            categorical_features=self.cat_idx, categorical_names=self.cat_names,
            class_names=["approved", "denied"], discretize_continuous=True,
            discretizer="quartile", kernel_width=kernel_width, random_state=seed)

    # ------------------------------------------------------------------
    def explain(self, x: pd.DataFrame, seed: int = SEED, num_samples: int = LIME_NUM_SAMPLES,
                num_features: int = LIME_NUM_FEATURES, kernel_width: float = LIME_KERNEL_WIDTH,
                with_lime: bool = True) -> dict:
        """Explain one application (a one-row DataFrame with the feature columns)."""
        z = self.to_model_space(x)
        p = float(self.predict_proba(z)[0, 1])

        # ---- SHAP ----
        phi = np.asarray(self.shap_explainer.shap_values(z)).reshape(-1)[-len(self.features):]
        reconstructed = self.base_value + phi.sum()
        out = {
            "proba_denied": p,
            "predicted_label": "denied" if p >= self.threshold else "approved",
            "threshold": self.threshold,
            "values": {f: float(v) for f, v in zip(self.features, z[0])},
            "shap": {
                "values": dict(zip(self.features, phi.astype(float))),
                "base_value": self.base_value,
                "reconstructed": float(reconstructed),
                "model_output": p,
                "abs_error": float(abs(reconstructed - p)),
                "scale": "probability of denial",
            },
        }
        if not with_lime:
            return out

        # ---- LIME ----
        exp = self.lime_explainer(seed, kernel_width).explain_instance(
            z[0], self.predict_proba, labels=(1,), num_features=num_features, num_samples=num_samples)
        weights = {self.features[i]: float(w) for i, w in exp.as_map()[1]}
        out["lime"] = {
            "weights": weights,
            "rules": [(rule, float(w)) for rule, w in exp.as_list(label=1)],
            "fidelity_r2": float(exp.score),
            "surrogate_prediction": float(np.ravel(exp.local_pred)[0]),
            "model_prediction": p,
            "intercept": float(exp.intercept[1]),
            "seed": seed, "num_samples": num_samples, "num_features": num_features,
            "kernel_width": kernel_width,
        }
        out["agreement"] = agreement(out["shap"]["values"], weights)
        return out


def top_k(scores: dict, k: int = 3) -> list:
    return [f for f, _ in sorted(scores.items(), key=lambda kv: -abs(kv[1]))[:k]]


def agreement(shap_values: dict, lime_weights: dict, k: int = 3) -> dict:
    """Top-k overlap (|intersection| / k) and sign agreement on the shared features."""
    top_shap, top_lime = top_k(shap_values, k), top_k(lime_weights, k)
    shared = [f for f in top_shap if f in top_lime]
    same_sign = [np.sign(shap_values[f]) == np.sign(lime_weights[f]) for f in shared]
    return {"top_shap": top_shap, "top_lime": top_lime, "shared": shared,
            "top3_agreement": len(shared) / k,
            "directional_agreement": float(np.mean(same_sign)) if shared else None}


def plain_language(result: dict) -> str:
    """Short explanation for a non-technical user, built from the exact SHAP values."""
    p, base = result["proba_denied"], result["shap"]["base_value"]
    phi, vals = result["shap"]["values"], result["values"]
    up = sorted([f for f in phi if phi[f] > 0.005], key=lambda f: -phi[f])[:3]
    down = sorted([f for f in phi if phi[f] < -0.005], key=lambda f: phi[f])[:3]

    def item(f):  # "$" is escaped: Markdown renderers treat "$...$" as LaTeX
        value = format_value(f, vals[f]).replace("$", "\\$")
        return f"**{DISPLAY[f]}** = {value} ({phi[f] * 100:+.1f} pts)"

    verdict = ("likely to be **denied**" if result["predicted_label"] == "denied"
               else "likely to be **approved**")
    lines = [f"The model estimates a **{p:.0%} chance of denial**, compared with **{base:.0%}** for a typical "
             f"applicant, so this application looks {verdict}."]
    if up:
        lines.append("Main factors **raising** the risk: " + "; ".join(item(f) for f in up) + ".")
    if down:
        lines.append("Main factors **lowering** the risk: " + "; ".join(item(f) for f in down) + ".")
    ag = result.get("agreement")
    if ag:
        lines.append(f"LIME and SHAP agree on {len(ag['shared'])} of their top 3 factors.")
    return "\n\n".join(lines)


def reasons(result: dict, k: int = 3, min_points: float = 0.5) -> dict:
    """Top SHAP factors raising / lowering the denial risk, as structured data for the UI."""
    phi, vals = result["shap"]["values"], result["values"]

    def item(f):
        return {"feature": f, "label": DISPLAY[f], "value": format_value(f, vals[f]), "points": phi[f] * 100}

    order = sorted(phi, key=lambda f: -abs(phi[f]))
    up = [item(f) for f in order if phi[f] * 100 >= min_points][:k]
    down = [item(f) for f in order if phi[f] * 100 <= -min_points][:k]
    return {"raises": up, "lowers": down}
