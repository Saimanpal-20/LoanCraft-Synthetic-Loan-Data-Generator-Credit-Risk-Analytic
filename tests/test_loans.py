"""
test_loans.py - Unit Tests for LoanGenerator and Financial EMI Formula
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
from src.loan_generator import LoanGenerator, generate_loans, calculate_emi
from config.settings import LOAN_CONFIG


class TestEMICalculation:
    """Test standard financial mathematics for Equated Monthly Installment (EMI)."""

    def test_standard_emi_known_values(self):
        """
        Verify known textbook financial formula value:
        $10,000 principal at 12.0% annual interest over 12 months = $888.49
        """
        emi = calculate_emi(principal=10000.0, annual_interest_rate=12.0, term_months=12)
        assert emi == 888.49

    def test_five_year_auto_loan_emi(self):
        """
        Verify 5-year loan:
        $25,000 principal at 7.5% annual interest over 60 months = $500.95
        """
        emi = calculate_emi(principal=25000.0, annual_interest_rate=7.5, term_months=60)
        assert emi == 500.95

    def test_zero_interest_rate_edge_case(self):
        """Zero interest rate loan should divide principal equally across tenure."""
        emi = calculate_emi(principal=12000.0, annual_interest_rate=0.0, term_months=12)
        assert emi == 1000.0

    def test_vectorized_emi_array_input(self):
        """Verify calculate_emi operates over NumPy arrays and Pandas Series."""
        principals = np.array([10000.0, 20000.0])
        rates = np.array([12.0, 6.0])
        terms = np.array([12, 24])
        
        emis = calculate_emi(principals, rates, terms)
        assert len(emis) == 2
        assert emis[0] == 888.49
        assert emis[1] == 886.41


class TestLoanGenerator:
    """Test loan portfolio generation and referential customer integrity."""

    @pytest.fixture
    def sample_customers(self):
        return generate_customers(count=500, seed=42)

    def test_referential_integrity(self, sample_customers):
        """Ensure every loan references an existing customer ID."""
        loans_df = generate_loans(sample_customers, seed=42)
        
        customer_id_set = set(sample_customers["customer_id"])
        loan_customer_id_set = set(loans_df["customer_id"])
        
        # Every customer_id in loans must be in customer_id_set
        assert loan_customer_id_set.issubset(customer_id_set)

    def test_multiple_loans_per_customer(self, sample_customers):
        """Ensure multiple loans per customer exist as configured."""
        loans_df = generate_loans(sample_customers, seed=42)
        
        # Total loans should exceed total customers due to multi-loan logic
        assert len(loans_df) > len(sample_customers)
        
        # Check loan counts per customer
        loans_per_cust = loans_df["customer_id"].value_counts()
        assert (loans_per_cust > 1).any(), "Expected some customers to have multiple loans."
        assert loans_per_cust.max() <= 3, "No customer should exceed MAX_LOANS_PER_CUSTOMER."

    def test_loan_bounds(self, sample_customers):
        """Ensure loan amounts and interest rates fall within configured limits."""
        loans_df = generate_loans(sample_customers, seed=42)
        amt_cfg = LOAN_CONFIG["amount"]
        rate_cfg = LOAN_CONFIG["interest_rate"]
        
        assert (loans_df["loan_amount"] >= amt_cfg["min"]).all()
        assert (loans_df["loan_amount"] <= amt_cfg["max"]).all()
        assert (loans_df["interest_rate"] >= rate_cfg["min"]).all()
        assert (loans_df["interest_rate"] <= rate_cfg["max"]).all()

    def test_reproducibility(self, sample_customers):
        """Ensure identical seeds yield identical loan datasets."""
        loans_1 = generate_loans(sample_customers, seed=99)
        loans_2 = generate_loans(sample_customers, seed=99)
        pd.testing.assert_frame_equal(loans_1, loans_2)

    def test_empty_customer_df_raises_error(self):
        """Passing an empty customer DataFrame should raise a ValueError."""
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError):
            generate_loans(empty_df)
