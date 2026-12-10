"""Central configuration: paths, random seed, feature definitions and labels."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "hmda_az_2025.csv"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"

SEED = 42
TEST_SIZE = 0.20
TARGET = "denied"  # 1 = application denied, 0 = loan originated

# CFPB HMDA Data Browser query: Arizona, 2025, home-purchase loans,
# action_taken 1 (originated) or 3 (denied).
DATA_URL = (
    "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
    "?states=AZ&years=2025&actions_taken=1,3&loan_purposes=1"
)

# ---------------------------------------------------------------------------
# Features. All are known at application time and none is a protected
# attribute (race, ethnicity, sex, age are excluded on purpose).
# Order matters: numeric first, then categorical. The tree pipeline keeps this
# order, so explanation column i always equals FEATURES[i].
# ---------------------------------------------------------------------------
CANDIDATE_NUMERIC = [
    "loan_amount",                 # USD
    "property_value",              # USD
    "income",                      # USD thousands per year
    "loan_to_value_ratio",         # %
    "debt_to_income_ratio",        # % (HMDA bins mapped to numbers)
    "loan_to_income_ratio",        # engineered: loan_amount / (income * 1000)
    "loan_term",                   # months
    "total_units",                 # dwelling units
    "tract_to_msa_income_percentage",
    "ffiec_msa_md_median_family_income",
    "tract_owner_occupied_units",
    "tract_median_age_of_housing_units",
]

CANDIDATE_CATEGORICAL = [
    "loan_type",
    "lien_status",
    "occupancy_type",
    "construction_method",
    "open_end_line_of_credit",
    "business_or_commercial_purpose",
    "interest_only_payment",
    "balloon_payment",
    "adjustable_rate",
    "submission_of_application",
    "conforming_loan_limit",
    "aus",
    "credit_score_model",
    "has_co_applicant",
]

CANDIDATE_FEATURES = CANDIDATE_NUMERIC + CANDIDATE_CATEGORICAL  # 26

# Dropped after the permutation-importance check (notebook section 6):
# ~zero importance, or values an end-user cannot know. See docs/PROJECT_DECISIONS.md.
DROPPED_AFTER_SELECTION = [
    "conforming_loan_limit",              # importance 0.000, derived from loan amount
    "total_units",                        # importance 0.000, almost always 1
    "balloon_payment",                    # importance 0.000
    "tract_owner_occupied_units",         # small, unknowable for a user
    "tract_median_age_of_housing_units",  # small, unknowable for a user
]

FEATURES_21 = [c for c in CANDIDATE_FEATURES if c not in DROPPED_AFTER_SELECTION]

# Dropped after the redundancy audit: formula copies of other features
# (no accuracy loss when removed, see the notebook, section 7).
DROPPED_AS_REDUNDANT = [
    "loan_to_income_ratio",  # = loan_amount / income
    "loan_amount",           # = loan_to_value_ratio x property_value (still asked in the app to compute LTV)
]

_DROPPED = DROPPED_AFTER_SELECTION + DROPPED_AS_REDUNDANT
NUMERIC = [c for c in CANDIDATE_NUMERIC if c not in _DROPPED]          # 7
CATEGORICAL = [c for c in CANDIDATE_CATEGORICAL if c not in _DROPPED]  # 12
FEATURES = NUMERIC + CATEGORICAL                                       # 19

# Human-readable names (used in the app and in plots).
DISPLAY = {
    "loan_amount": "Loan amount ($)",
    "property_value": "Property value ($)",
    "income": "Annual income ($k)",
    "loan_to_value_ratio": "Loan-to-value (%)",
    "debt_to_income_ratio": "Debt-to-income (%)",
    "loan_to_income_ratio": "Loan / income (x)",
    "loan_term": "Loan term (months)",
    "total_units": "Dwelling units",
    "tract_to_msa_income_percentage": "Tract income vs metro (%)",
    "ffiec_msa_md_median_family_income": "Metro median family income ($)",
    "tract_owner_occupied_units": "Owner-occupied units in tract",
    "tract_median_age_of_housing_units": "Median housing age in tract (yrs)",
    "loan_type": "Loan type",
    "lien_status": "Lien status",
    "occupancy_type": "Occupancy",
    "construction_method": "Construction",
    "open_end_line_of_credit": "Open-end line of credit",
    "business_or_commercial_purpose": "Business purpose",
    "interest_only_payment": "Interest-only payments",
    "balloon_payment": "Balloon payment",
    "adjustable_rate": "Adjustable rate",
    "submission_of_application": "Applied directly to lender",
    "conforming_loan_limit": "Within conforming limit",
    "aus": "Automated underwriting system",
    "credit_score_model": "Credit scoring model",
    "has_co_applicant": "Has co-applicant",
}

# Category codes -> labels (codes follow the HMDA data dictionary, some grouped).
YES_NO = {1: "Yes", 0: "No"}
CATEGORY_LABELS = {
    "loan_type": {1: "Conventional", 2: "FHA-insured", 3: "VA-guaranteed", 4: "USDA / RHS"},
    "lien_status": {1: "First lien", 2: "Subordinate lien"},
    "occupancy_type": {1: "Principal residence", 2: "Second residence", 3: "Investment property"},
    "construction_method": {1: "Site-built", 2: "Manufactured home"},
    "open_end_line_of_credit": YES_NO,
    "business_or_commercial_purpose": YES_NO,
    "interest_only_payment": YES_NO,
    "balloon_payment": YES_NO,
    "adjustable_rate": YES_NO,
    "submission_of_application": YES_NO,
    "conforming_loan_limit": YES_NO,
    "aus": {
        1: "Fannie Mae DU", 2: "Freddie Mac LPA", 3: "FHA TOTAL Scorecard",
        4: "USDA GUS", 5: "Other AUS", 6: "No AUS used", 7: "Lender's internal system",
    },
    "credit_score_model": {
        1: "Classic bureau FICO", 2: "More than one model", 3: "No credit score used", 4: "Other / newer model",
    },
    "has_co_applicant": YES_NO,
}

# Columns that leak the outcome. They are never used; listed for documentation.
LEAKAGE_COLUMNS = {
    "interest_rate": "only exists for originated loans",
    "rate_spread": "only exists for originated loans",
    "total_loan_costs": "only exists for originated loans",
    "origination_charges": "only exists for originated loans",
    "discount_points": "only exists for originated loans",
    "lender_credits": "only exists for originated loans",
    "total_points_and_fees": "only exists for originated loans",
    "hoepa_status": "set after the decision (3 = not applicable for denials)",
    "purchaser_type": "who bought the loan after closing",
    "denial_reason-1..4": "the reason for the decision itself",
    "preapproval": "denied pre-approvals are action 7 and are filtered out -> 0% denial",
    "initially_payable_to_institution": "code 3 (not applicable) is 100% denied",
}
