"""
data_validator.py
-----------------
Automated data quality engine for LoanCraft. Runs 15 deterministic audit checks
covering schema completeness, duplicate keys, numeric boundaries, referential
integrity, and EMI formula accuracy. Results are returned as a structured dict
and optionally saved to output/reports/quality_report.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import (
    CUSTOMER_CONFIG,
    LOAN_CONFIG,
    REPORTS_DIR,
    RISK_CONFIG,
)
from src.loan_generator import calculate_emi


class DataValidator:
    """Runs the full battery of data quality checks and produces an audit report."""

    def __init__(self) -> None:
        self.reports_dir = Path(REPORTS_DIR)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def validate_dataset(
        self,
        customers_df: pd.DataFrame,
        loans_df: pd.DataFrame,
        analytics_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Execute all checks and return a structured quality report.

        Args:
            customers_df: Output of :func:`generate_customers`.
            loans_df:     Output of :func:`generate_loans`.
            analytics_df: Optional enriched DataFrame from :func:`evaluate_credit_risk`.

        Returns:
            Dict with keys ``summary``, ``checks``, and ``warnings``.
        """
        checks: List[Dict[str, Any]] = []

        # --------------------------------------------------------------
        # Customer checks
        # --------------------------------------------------------------
        cust_nulls = int(customers_df.isnull().sum().sum())
        checks.append(self._check(
            "Customer Completeness",
            cust_nulls == 0,
            f"{cust_nulls} missing values across {len(customers_df):,} customer records.",
        ))

        cust_dups = int(customers_df["customer_id"].duplicated().sum())
        checks.append(self._check(
            "Customer ID Uniqueness",
            cust_dups == 0,
            f"{cust_dups} duplicate customer IDs.",
        ))

        age_min, age_max = CUSTOMER_CONFIG["age"]["min"], CUSTOMER_CONFIG["age"]["max"]
        bad_ages = int(((customers_df["age"] < age_min) | (customers_df["age"] > age_max)).sum())
        checks.append(self._check(
            f"Customer Age Range [{age_min}-{age_max}]",
            bad_ages == 0,
            f"{bad_ages} customers outside the valid age range.",
        ))

        min_income = CUSTOMER_CONFIG["income"]["min_income"]
        below_min  = int((customers_df["annual_income"] < min_income).sum())
        checks.append(self._check(
            "Annual Income Boundary",
            below_min == 0,
            f"{below_min} customers with income below ${min_income:,}.",
        ))

        impossible_tenure = int(
            (customers_df["years_employed"] > (customers_df["age"] - 18)).sum()
        )
        checks.append(self._check(
            "Employment Tenure Logic",
            impossible_tenure == 0,
            f"{impossible_tenure} customers with years_employed > (age - 18).",
        ))

        # --------------------------------------------------------------
        # Loan checks
        # --------------------------------------------------------------
        loan_nulls = int(loans_df.isnull().sum().sum())
        checks.append(self._check(
            "Loan Completeness",
            loan_nulls == 0,
            f"{loan_nulls} missing values across {len(loans_df):,} loan records.",
        ))

        loan_dups = int(loans_df["loan_id"].duplicated().sum())
        checks.append(self._check(
            "Loan ID Uniqueness",
            loan_dups == 0,
            f"{loan_dups} duplicate loan IDs.",
        ))

        orphaned = int((~loans_df["customer_id"].isin(customers_df["customer_id"])).sum())
        checks.append(self._check(
            "Referential Integrity (loans -> customers)",
            orphaned == 0,
            f"{orphaned} loans reference non-existent customer IDs.",
        ))

        amt_min, amt_max = LOAN_CONFIG["amount"]["min"], LOAN_CONFIG["amount"]["max"]
        bad_amounts = int(
            ((loans_df["loan_amount"] < amt_min) | (loans_df["loan_amount"] > amt_max)).sum()
        )
        checks.append(self._check(
            f"Loan Amount Range [${amt_min:,}-${amt_max:,}]",
            bad_amounts == 0,
            f"{bad_amounts} loans outside the valid amount range.",
        ))

        rate_min, rate_max = LOAN_CONFIG["interest_rate"]["min"], LOAN_CONFIG["interest_rate"]["max"]
        bad_rates = int(
            ((loans_df["interest_rate"] < rate_min) | (loans_df["interest_rate"] > rate_max)).sum()
        )
        checks.append(self._check(
            f"Interest Rate Range [{rate_min}%-{rate_max}%]",
            bad_rates == 0,
            f"{bad_rates} loans with interest rate outside [{rate_min}%, {rate_max}%].",
        ))

        # EMI formula accuracy check (tolerance: $1.00 to account for rounding)
        recomputed_emi = calculate_emi(
            loans_df["loan_amount"].values,
            loans_df["interest_rate"].values,
            loans_df["loan_term_months"].values,
        )
        emi_errors = int((np.abs(loans_df["monthly_emi"].values - recomputed_emi) > 1.0).sum())
        checks.append(self._check(
            "EMI Formula Accuracy (tolerance $1.00)",
            emi_errors == 0,
            f"{emi_errors} loans with EMI discrepancy > $1.00.",
        ))

        valid_purposes = set(LOAN_CONFIG["purposes"]["categories"])
        bad_purposes   = int((~loans_df["loan_purpose"].isin(valid_purposes)).sum())
        checks.append(self._check(
            "Loan Purpose Category Validity",
            bad_purposes == 0,
            f"{bad_purposes} loans with an unrecognised loan purpose.",
        ))

        # --------------------------------------------------------------
        # Credit risk checks (optional)
        # --------------------------------------------------------------
        if analytics_df is not None and not analytics_df.empty:
            s_min, s_max = RISK_CONFIG["credit_score"]["min"], RISK_CONFIG["credit_score"]["max"]
            bad_scores   = int(
                ((analytics_df["credit_score"] < s_min) | (analytics_df["credit_score"] > s_max)).sum()
            )
            checks.append(self._check(
                f"Credit Score Boundary [{s_min}-{s_max}]",
                bad_scores == 0,
                f"{bad_scores} records with an invalid credit score.",
            ))

            bad_probs = int(
                ((analytics_df["default_probability"] < 0.0) | (analytics_df["default_probability"] > 1.0)).sum()
            )
            checks.append(self._check(
                "Default Probability Range [0.0-1.0]",
                bad_probs == 0,
                f"{bad_probs} records with default probability outside [0, 1].",
            ))

            rejected_defaults = int(
                ((analytics_df["loan_status"] == "Rejected") & (analytics_df["is_default"] == 1)).sum()
            )
            checks.append(self._check(
                "Rejected Loan Default Status",
                rejected_defaults == 0,
                f"{rejected_defaults} rejected loans incorrectly flagged as defaulted.",
            ))

        # --------------------------------------------------------------
        # Aggregate
        # --------------------------------------------------------------
        total_checks  = len(checks)
        passed_checks = sum(1 for c in checks if c["passed"])
        total_cells   = (customers_df.shape[0] * customers_df.shape[1]) + (loans_df.shape[0] * loans_df.shape[1])
        total_missing = cust_nulls + loan_nulls
        completeness  = round(((total_cells - total_missing) / max(total_cells, 1)) * 100.0, 2)

        return {
            "summary": {
                "total_checks":          total_checks,
                "passed_checks":         passed_checks,
                "failed_checks":         total_checks - passed_checks,
                "overall_status":        "PASSED" if passed_checks == total_checks else "FAILED",
                "completeness_score_pct": completeness,
                "duplicate_records":     cust_dups + loan_dups,
            },
            "checks":   checks,
            "warnings": [c["details"] for c in checks if not c["passed"]],
        }

    def save_report(self, report: Dict[str, Any], filename: str = "quality_report.json") -> Path:
        """Serialise the quality report to JSON on disk."""
        path = self.reports_dir / filename
        path.write_text(json.dumps(report, indent=4), encoding="utf-8")
        return path

    @staticmethod
    def _check(name: str, passed: bool, details: str) -> Dict[str, Any]:
        return {"check_name": name, "passed": passed, "details": details}


def validate_all(
    customers_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    analytics_df: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Module-level convenience wrapper: validate and optionally persist the report."""
    validator = DataValidator()
    report    = validator.validate_dataset(customers_df, loans_df, analytics_df)
    if save:
        validator.save_report(report)
    return report