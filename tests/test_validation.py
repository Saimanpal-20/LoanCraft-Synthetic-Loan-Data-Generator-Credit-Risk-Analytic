"""
test_validation.py - Unit Tests for DataValidator Quality Engine
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
import pandas as pd
from src.customer_generator import generate_customers
from src.loan_generator import generate_loans
from src.credit_risk import evaluate_credit_risk
from src.data_validator import DataValidator, validate_all


class TestDataValidator:

    @pytest.fixture
    def valid_data(self):
        cust_df = generate_customers(count=200, seed=42)
        loans_df = generate_loans(cust_df, seed=42)
        risk_df = evaluate_credit_risk(cust_df, loans_df, seed=42)
        return cust_df, loans_df, risk_df

    def test_clean_data_passes_all_checks(self, valid_data):
        """Ensure properly generated synthetic datasets achieve 100% pass rate."""
        cust_df, loans_df, risk_df = valid_data
        validator = DataValidator()
        report = validator.validate_dataset(cust_df, loans_df, risk_df)

        assert report["summary"]["overall_status"] == "PASSED"
        assert report["summary"]["failed_checks"] == 0
        assert report["summary"]["passed_checks"] == report["summary"]["total_checks"]
        assert report["summary"]["completeness_score_pct"] == 100.0

    def test_detects_missing_values(self, valid_data):
        """Inject NaNs and verify the validator catches them."""
        cust_df, loans_df, risk_df = valid_data
        corrupted_cust = cust_df.copy()
        corrupted_cust.loc[0, "annual_income"] = np.nan

        validator = DataValidator()
        report = validator.validate_dataset(corrupted_cust, loans_df, risk_df)

        assert report["summary"]["overall_status"] == "FAILED"
        completeness_check = next(c for c in report["checks"] if "Customer Completeness" in c["check_name"])
        assert not completeness_check["passed"]

    def test_detects_duplicate_customer_ids(self, valid_data):
        """Inject duplicate customer ID and verify detection."""
        cust_df, loans_df, risk_df = valid_data
        corrupted_cust = cust_df.copy()
        corrupted_cust.loc[1, "customer_id"] = corrupted_cust.loc[0, "customer_id"]

        validator = DataValidator()
        report = validator.validate_dataset(corrupted_cust, loans_df, risk_df)

        dup_check = next(c for c in report["checks"] if "Customer ID Uniqueness" in c["check_name"])
        assert not dup_check["passed"]

    def test_detects_orphaned_loans(self, valid_data):
        """Inject non-existent customer foreign key and verify detection."""
        cust_df, loans_df, risk_df = valid_data
        corrupted_loans = loans_df.copy()
        corrupted_loans.loc[0, "customer_id"] = "CUST-999999"

        validator = DataValidator()
        report = validator.validate_dataset(cust_df, corrupted_loans, risk_df)

        ref_check = next(c for c in report["checks"] if "Referential Integrity" in c["check_name"])
        assert not ref_check["passed"]

    def test_detects_invalid_credit_scores(self, valid_data):
        """Inject out-of-bound credit score and verify detection."""
        cust_df, loans_df, risk_df = valid_data
        corrupted_risk = risk_df.copy()
        corrupted_risk.loc[0, "credit_score"] = 950  # Over max 850

        validator = DataValidator()
        report = validator.validate_dataset(cust_df, loans_df, corrupted_risk)

        score_check = next(c for c in report["checks"] if "Credit Score Boundary" in c["check_name"])
        assert not score_check["passed"]

    def test_detects_inaccurate_emi(self, valid_data):
        """Inject wrong EMI figure and verify formula accuracy check catches it."""
        cust_df, loans_df, risk_df = valid_data
        corrupted_loans = loans_df.copy()
        corrupted_loans.loc[0, "monthly_emi"] = corrupted_loans.loc[0, "monthly_emi"] + 50.0

        validator = DataValidator()
        report = validator.validate_dataset(cust_df, corrupted_loans, risk_df)

        emi_check = next(c for c in report["checks"] if "EMI Formula Accuracy" in c["check_name"])
        assert not emi_check["passed"]

    def test_save_report_creates_json_file(self, valid_data):
        """Verify report gets saved to disk in JSON format."""
        cust_df, loans_df, risk_df = valid_data
        validator = DataValidator()
        report = validator.validate_dataset(cust_df, loans_df, risk_df)
        saved_path = validator.save_report(report, filename="test_quality_report.json")

        assert saved_path.exists()
        assert saved_path.suffix == ".json"
        saved_path.unlink()  # Clean up test file
