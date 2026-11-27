"""
test_customers.py - Unit Tests for CustomerGenerator
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from src.customer_generator import CustomerGenerator, generate_customers
from config.settings import CUSTOMER_CONFIG


class TestCustomerGenerator:

    def test_customer_count_and_columns(self):
        """Verify the exact number of rows and columns generated."""
        count = 500
        df = generate_customers(count=count, seed=123)
        
        assert len(df) == count
        expected_cols = [
            "customer_id", "age", "gender", "marital_status",
            "education_level", "employment_type", "annual_income",
            "years_employed", "residential_status", "region"
        ]
        assert list(df.columns) == expected_cols

    def test_unique_customer_ids(self):
        """Ensure all generated customer IDs are strictly unique."""
        count = 1000
        df = generate_customers(count=count, seed=42)
        assert df["customer_id"].nunique() == count
        assert df["customer_id"].iloc[0] == "CUST-000001"

    def test_age_bounds(self):
        """Ensure all borrower ages fall within configured demographic limits."""
        df = generate_customers(count=2000, seed=42)
        min_age = CUSTOMER_CONFIG["age"]["min"]
        max_age = CUSTOMER_CONFIG["age"]["max"]
        
        assert (df["age"] >= min_age).all(), f"Found age below {min_age}"
        assert (df["age"] <= max_age).all(), f"Found age above {max_age}"

    def test_employment_tenure_logical_constraints(self):
        """Ensure years of employment does not exceed (age - 18) and is 0 for unemployed."""
        df = generate_customers(count=2000, seed=42)
        
        # Rule 1: years_employed <= age - 18
        max_working_years = df["age"] - 18
        assert (df["years_employed"] <= max_working_years).all(), "Found customer with impossible working years!"
        
        # Rule 2: Non-negative years employed
        assert (df["years_employed"] >= 0).all()
        
        # Rule 3: Unemployed individuals must have 0 years of current employment
        unemployed = df[df["employment_type"] == "Unemployed"]
        assert (unemployed["years_employed"] == 0).all(), "Unemployed customer has non-zero employment years!"

    def test_annual_income_bounds(self):
        """Ensure income falls within configured positive boundaries."""
        df = generate_customers(count=2000, seed=42)
        min_income = CUSTOMER_CONFIG["income"]["min_income"]
        max_income = CUSTOMER_CONFIG["income"]["max_income"]
        
        assert (df["annual_income"] >= min_income).all()
        assert (df["annual_income"] <= max_income).all()

    def test_reproducibility_with_seed(self):
        """Ensure identical seeds generate identical customer datasets."""
        df_1 = generate_customers(count=100, seed=999)
        df_2 = generate_customers(count=100, seed=999)
        
        pd.testing.assert_frame_equal(df_1, df_2)

    def test_different_seeds_produce_different_data(self):
        """Ensure different seeds produce distinct datasets."""
        df_1 = generate_customers(count=100, seed=1)
        df_2 = generate_customers(count=100, seed=2)
        
        assert not df_1.equals(df_2)

    def test_invalid_count_raises_error(self):
        """Ensure negative or zero counts raise a ValueError."""
        with pytest.raises(ValueError):
            generate_customers(count=0)
        
        with pytest.raises(ValueError):
            generate_customers(count=-50)
