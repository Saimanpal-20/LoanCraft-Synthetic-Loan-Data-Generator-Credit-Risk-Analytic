"""
test_credit_risk.py - Unit Tests for CreditRiskEngine & Probabilistic Default Model
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from src.customer_generator import generate_customers
from src.loan_generator import generate_loans
from src.credit_risk import CreditRiskEngine, evaluate_credit_risk, sigmoid
from config.settings import RISK_CONFIG


class TestCreditRiskEngine:

    @pytest.fixture
    def sample_portfolio(self):
        customers_df = generate_customers(count=1000, seed=42)
        loans_df = generate_loans(customers_df, seed=42)
        analytics_df = evaluate_credit_risk(customers_df, loans_df, seed=42)
        return analytics_df

    def test_credit_score_boundaries(self, sample_portfolio):
        """Ensure all synthetic credit scores fall strictly in 300 - 850."""
        scores = sample_portfolio["credit_score"]
        assert (scores >= 300).all(), "Found credit score below 300!"
        assert (scores <= 850).all(), "Found credit score above 850!"

    def test_default_probability_bounds(self, sample_portfolio):
        """Ensure all calculated default probabilities fall within [0.0, 1.0]."""
        probs = sample_portfolio["default_probability"]
        assert (probs >= 0.0).all()
        assert (probs <= 1.0).all()

    def test_default_rate_realism(self, sample_portfolio):
        """Ensure overall default rate on funded loans is realistic (between 3% and 15%)."""
        approved_loans = sample_portfolio[sample_portfolio["loan_status"] == "Approved"]
        default_rate = approved_loans["is_default"].mean()
        assert 0.03 <= default_rate <= 0.15, f"Unexpected default rate: {default_rate:.2%}"

    def test_rejected_loans_cannot_default(self, sample_portfolio):
        """Rejected loan applications were never funded and therefore cannot default."""
        rejected_loans = sample_portfolio[sample_portfolio["loan_status"] == "Rejected"]
        assert (rejected_loans["is_default"] == 0).all(), "Found default on a rejected loan application!"

    def test_credit_score_vs_default_probability_correlation(self, sample_portfolio):
        """Statistical relationship check: Poor credit scores must have higher default risk than Exceptional."""
        poor_scores = sample_portfolio[sample_portfolio["risk_tier"] == "Poor"]
        exceptional_scores = sample_portfolio[sample_portfolio["risk_tier"] == "Exceptional"]
        
        avg_poor_risk = poor_scores["default_probability"].mean()
        avg_exceptional_risk = exceptional_scores["default_probability"].mean()
        
        assert avg_poor_risk > avg_exceptional_risk, (
            f"Expected Poor risk ({avg_poor_risk:.3f}) > Exceptional risk ({avg_exceptional_risk:.3f})"
        )

    def test_debt_to_income_boundaries(self, sample_portfolio):
        """Ensure DTI is non-negative and reasonable."""
        dti = sample_portfolio["debt_to_income"]
        assert (dti >= 0.0).all()

    def test_reproducibility(self):
        """Ensure identical seeds yield identical risk calculations."""
        cust = generate_customers(count=100, seed=77)
        loans = generate_loans(cust, seed=77)
        
        df_1 = evaluate_credit_risk(cust, loans, seed=77)
        df_2 = evaluate_credit_risk(cust, loans, seed=77)
        
        pd.testing.assert_frame_equal(df_1, df_2)

    def test_empty_input_raises_error(self):
        """Verify passing empty DataFrames raises a ValueError."""
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError):
            evaluate_credit_risk(empty_df, empty_df)
