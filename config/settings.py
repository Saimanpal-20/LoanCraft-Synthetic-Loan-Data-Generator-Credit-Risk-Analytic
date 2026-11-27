"""
settings.py
-----------
Central configuration for LoanCraft. All financial boundaries, distribution
parameters, and directory paths live here — no magic numbers scattered across modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

# Datasets organized cleanly by lifecycle stage
DATA_DIR            = BASE_DIR / "data"
RAW_DATA_DIR        = DATA_DIR / "raw"
PROCESSED_DATA_DIR  = DATA_DIR / "processed"

# Generated reports & charts live in output/
OUTPUT_DIR          = BASE_DIR / "output"
REPORTS_DIR         = OUTPUT_DIR / "reports"
CHARTS_DIR          = OUTPUT_DIR / "charts"

# Legacy aliases
DATASETS_DIR        = PROCESSED_DATA_DIR
DATASETS_OUTPUT_DIR = PROCESSED_DATA_DIR
REPORTS_OUTPUT_DIR  = REPORTS_DIR
CHARTS_OUTPUT_DIR   = CHARTS_DIR

# ---------------------------------------------------------------------------
# Pipeline defaults
# ---------------------------------------------------------------------------
DEFAULT_CUSTOMER_COUNT: int = 20_000
DEFAULT_RANDOM_SEED: int    = 42

MULTI_LOAN_PROBABILITY: float = 0.35   # ~35% of borrowers hold a second facility
MAX_LOANS_PER_CUSTOMER: int   = 3

# ---------------------------------------------------------------------------
# Customer demographics
# ---------------------------------------------------------------------------
CUSTOMER_CONFIG = {
    "age": {
        "min": 18, "max": 75,
        "mean": 38.5, "std": 12.0
    },
    "genders": {
        "categories":    ["Female", "Male", "Non-Binary"],
        "probabilities": [0.49,     0.49,   0.02]
    },
    "marital_status": {
        "categories":    ["Single", "Married", "Divorced", "Widowed"],
        "probabilities": [0.38,     0.48,     0.11,       0.03]
    },
    "education_levels": {
        "categories":    ["High School", "Associate", "Bachelor", "Master", "Doctorate"],
        "probabilities": [0.25,          0.15,        0.40,       0.16,     0.04]
    },
    "employment_types": {
        "categories":    ["Salaried", "Self-Employed", "Business Owner", "Contractor", "Unemployed"],
        "probabilities": [0.60,       0.18,            0.12,            0.07,          0.03]
    },
    "regions": {
        "categories":    ["North", "South", "East", "West", "Central"],
        "probabilities": [0.25,    0.25,    0.20,   0.18,   0.12]
    },
    "residential_status": {
        "categories":    ["Rented", "Mortgaged", "Owned", "Living with Family"],
        "probabilities": [0.42,     0.35,        0.15,    0.08]
    },
    "income": {
        # Log-normal shape: mode ~$50k, median ~$65k, long right tail
        "log_mean":   11.0,
        "log_std":    0.55,
        "min_income": 12_000,
        "max_income": 450_000
    }
}

# ---------------------------------------------------------------------------
# Loan product parameters
# ---------------------------------------------------------------------------
LOAN_CONFIG = {
    "purposes": {
        "categories": [
            "Debt Consolidation", "Home Improvement", "Personal",
            "Auto Purchase", "Education", "Small Business", "Medical"
        ],
        "probabilities": [0.32, 0.20, 0.15, 0.13, 0.08, 0.07, 0.05]
    },
    "types": {
        "categories":    ["Secured", "Unsecured"],
        "probabilities": [0.45,      0.55]
    },
    "terms_months": {
        "categories":    [12,   24,   36,   48,   60,   84,   120],
        "probabilities": [0.08, 0.14, 0.32, 0.20, 0.18, 0.05, 0.03]
    },
    "amount": {
        "min": 1_000,
        "max": 150_000,
        "mean_multiplier": 0.45
    },
    "interest_rate": {
        "min": 4.5, "max": 28.5, "base_rate": 6.5
    },
    "statuses": {
        "categories":             ["Approved", "Rejected"],
        "approval_rate_baseline": 0.82
    }
}

# ---------------------------------------------------------------------------
# Credit risk model parameters
# ---------------------------------------------------------------------------
RISK_CONFIG = {
    "credit_score": {
        "min": 300, "max": 850,
        "mean": 680, "std": 75,
        "tiers": {
            "Poor":        (300, 579),
            "Fair":        (580, 669),
            "Good":        (670, 739),
            "Very Good":   (740, 799),
            "Exceptional": (800, 850)
        }
    },
    "dti": {
        "low_risk_threshold":      0.30,
        "moderate_risk_threshold": 0.43,
        "high_risk_threshold":     0.50
    },
    "default_model": {
        "baseline_default_prob": 0.08,
        # Logistic calibration weights — tuned to produce a ~7-9% portfolio default rate
        "weights": {
            "credit_score":      -0.012,  # higher score = lower risk
            "dti":                3.5,    # higher DTI = higher risk
            "past_defaults":      1.25,   # prior defaults compound risk
            "employment_length": -0.04,   # tenure reduces risk
            "loan_to_income":     1.8     # large loan relative to income = higher risk
        }
    }
}