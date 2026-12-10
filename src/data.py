"""Download, clean and split the HMDA data.

Cleaning here is row-by-row and rule-based (no statistics are learned from the
data), so it can safely run before the train/test split without leakage.
Anything learned from data (imputation medians, scaling, encoders) happens
inside the scikit-learn Pipeline, fitted on training folds only.
"""
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CANDIDATE_FEATURES, DATA_RAW, DATA_URL, FEATURES, SEED, TARGET, TEST_SIZE

MISSING_CODES = ["", "NA", "Exempt", "1111"]

# HMDA reports DTI as bins outside 36-49 and as exact values inside. Map bins
# to a representative number so the feature is a single ordered numeric value.
DTI_MAP = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
UNITS_MAP = {"5-24": 5, "25-49": 25, "50-99": 50, "100-149": 100, ">149": 150}


def download(force: bool = False) -> None:
    """Fetch the raw CSV from the CFPB HMDA Data Browser API (~40 MB)."""
    if DATA_RAW.exists() and not force:
        return
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HMDA data to {DATA_RAW} ...")
    urllib.request.urlretrieve(DATA_URL, DATA_RAW)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace(MISSING_CODES, np.nan), errors="coerce")


def _yes_no(s: pd.Series) -> pd.Series:
    """HMDA flags use 1 = yes, 2 = no."""
    return s.map({"1": 1, "2": 0}).astype(float)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw HMDA table into the model's feature table plus target."""
    df = pd.DataFrame(index=raw.index)

    # --- numeric ---------------------------------------------------------
    df["loan_amount"] = _num(raw["loan_amount"])
    df["property_value"] = _num(raw["property_value"])
    income = _num(raw["income"])
    df["income"] = income.where(income >= 0)  # negative income is a data error
    ltv = _num(raw["loan_to_value_ratio"])
    df["loan_to_value_ratio"] = ltv.where(ltv <= 200)  # e.g. 57,142% is an entry error
    dti = raw["debt_to_income_ratio"].replace(DTI_MAP)
    df["debt_to_income_ratio"] = _num(dti)
    lti = df["loan_amount"] / (df["income"] * 1000)
    df["loan_to_income_ratio"] = lti.where(df["income"] > 0).clip(upper=50)
    df["loan_term"] = _num(raw["loan_term"])
    df["total_units"] = _num(raw["total_units"].replace(UNITS_MAP))

    tract_known = ~raw["census_tract"].isin(MISSING_CODES)
    for col in [
        "tract_to_msa_income_percentage",
        "tract_owner_occupied_units",
        "tract_median_age_of_housing_units",
    ]:
        df[col] = _num(raw[col]).where(tract_known)  # reported as 0 when the tract is unknown
    # A tract median income of 0% of the metro median is impossible: it is a missing value.
    df["tract_to_msa_income_percentage"] = df["tract_to_msa_income_percentage"].where(
        df["tract_to_msa_income_percentage"] > 0)
    msa_income = _num(raw["ffiec_msa_md_median_family_income"])
    df["ffiec_msa_md_median_family_income"] = msa_income.where(msa_income > 0)

    # --- categorical (stored as small integer codes) ----------------------
    df["loan_type"] = _num(raw["loan_type"])
    df["lien_status"] = _num(raw["lien_status"])
    df["occupancy_type"] = _num(raw["occupancy_type"])
    df["construction_method"] = _num(raw["construction_method"])
    df["open_end_line_of_credit"] = _yes_no(raw["open-end_line_of_credit"])
    df["business_or_commercial_purpose"] = _yes_no(raw["business_or_commercial_purpose"])
    df["interest_only_payment"] = _yes_no(raw["interest_only_payment"])
    df["balloon_payment"] = _yes_no(raw["balloon_payment"])
    intro = raw["intro_rate_period"]
    df["adjustable_rate"] = np.where(intro == "Exempt", np.nan, (~intro.isin(["", "NA"])).astype(float))
    df["submission_of_application"] = _yes_no(raw["submission_of_application"])
    df["conforming_loan_limit"] = raw["conforming_loan_limit"].map({"C": 1, "NC": 0}).astype(float)
    df["aus"] = _num(raw["aus-1"])

    score = raw["applicant_credit_score_type"]
    model = np.select(
        [score.isin(["1", "2", "3"]), score == "7", score == "9", score == "1111"],
        [1, 2, 3, np.nan],
        default=4,
    )
    df["credit_score_model"] = model
    co = raw["co-applicant_credit_score_type"]
    df["has_co_applicant"] = np.where(co == "1111", np.nan, (co != "10").astype(float))

    df[TARGET] = (raw["action_taken"] == "3").astype(int)
    return df[CANDIDATE_FEATURES + [TARGET]]


def load_clean() -> pd.DataFrame:
    download()
    raw = pd.read_csv(DATA_RAW, dtype=str, keep_default_na=False)
    return clean(raw)


def split(df: pd.DataFrame, features=None):
    """Stratified 80/20 split with a fixed seed. The test set is touched only
    for final evaluation and for evaluating explanations."""
    X, y = df[features or FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
