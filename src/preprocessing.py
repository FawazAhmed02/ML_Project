"""Shared preprocessing and metric helpers (no XGBoost / PyTorch imports here:
on macOS both ship their own OpenMP runtime and deadlock in one process)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, NUMERIC, SEED

SKEWED = [c for c in ["loan_amount", "property_value", "income", "loan_to_income_ratio"] if c in NUMERIC]


def linear_preprocessor() -> ColumnTransformer:
    """Logistic regression needs scaled numbers and one-hot categories."""
    plain = [c for c in NUMERIC if c not in SKEWED]
    return ColumnTransformer([
        ("skewed", Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]), SKEWED),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), plain),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])


def tree_preprocessor(numeric=None, categorical=None) -> ColumnTransformer:
    """Trees need no scaling or one-hot. Only imputation, which is one-to-one,
    so output column i is still FEATURES[i]. This is what lets LIME and SHAP
    explain the model directly in terms of the original input features."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric or NUMERIC),
        ("cat", SimpleImputer(strategy="most_frequent"), categorical or CATEGORICAL),
    ])


def holdout_split(X_train, y_train):
    """The same 80/20 split of the TRAINING data for every model, so the
    FT-Transformer (too slow for 5-fold CV) is compared on identical data."""
    return train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)


def ranking_metrics(y_true, proba, prefix="") -> dict:
    return {f"{prefix}pr_auc": average_precision_score(y_true, proba),
            f"{prefix}roc_auc": roc_auc_score(y_true, proba),
            f"{prefix}log_loss": log_loss(y_true, proba),
            f"{prefix}brier": brier_score_loss(y_true, proba)}


def best_f1_threshold(y_true, proba) -> float:
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])])


def test_metrics(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        **ranking_metrics(y_true, proba),
        "threshold": threshold,
        "accuracy": (tp + tn) / len(pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
