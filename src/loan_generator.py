"""
loan_generator.py
-----------------
Generates synthetic credit facilities linked to existing customer profiles.
Implements the standard banking EMI annuity formula and models realistic
multi-loan borrower behaviour with referential integrity.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional, Union

import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_RANDOM_SEED,
    LOAN_CONFIG,
    MAX_LOANS_PER_CUSTOMER,
    MULTI_LOAN_PROBABILITY,
)
from src.customer_generator import generate_customers


def calculate_emi(
    principal: Union[float, np.ndarray, pd.Series],
    annual_interest_rate: Union[float, np.ndarray, pd.Series],
    term_months: Union[int, np.ndarray, pd.Series],
) -> Union[float, np.ndarray]:
    """Calculate the Equated Monthly Installment (EMI) using the annuity formula.

    Formula::

        EMI = P * r * (1 + r)^n / ((1 + r)^n - 1)

    where ``P`` is principal, ``r`` is monthly interest rate, and ``n`` is term
    in months. Handles zero-interest loans (simple division) without warning.

    Accepts scalars, NumPy arrays, or Pandas Series — always returns rounded values.
    """
    p  = np.asarray(principal,            dtype=float)
    ar = np.asarray(annual_interest_rate, dtype=float)
    n  = np.asarray(term_months,          dtype=float)

    monthly_r  = ar / (12.0 * 100.0)
    compound   = np.power(1.0 + monthly_r, n)

    with np.errstate(divide="ignore", invalid="ignore"):
        emi = np.where(
            monthly_r == 0,
            p / n,
            (p * monthly_r * compound) / (compound - 1.0),
        )

    return float(np.round(emi, 2)) if np.ndim(principal) == 0 else np.round(emi, 2)


class LoanGenerator:
    """Generates a synthetic loan portfolio referencing existing customer records.

    Args:
        seed: Random seed for reproducibility.
    """

    # Loan amount scales with purpose: Small Business and Home Improvement are larger
    _PURPOSE_AMOUNT_MULTIPLIERS: dict[str, float] = {
        "Debt Consolidation": 1.15,
        "Home Improvement":   1.25,
        "Small Business":     1.40,
        "Auto Purchase":      0.90,
        "Education":          0.70,
        "Personal":           0.50,
        "Medical":            0.40,
    }

    def __init__(self, seed: Optional[int] = DEFAULT_RANDOM_SEED) -> None:
        self.seed = seed
        self.rng  = np.random.default_rng(seed)

    def generate(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        """Generate loan applications for every customer in *customers_df*.

        Each customer receives at least one loan. ~35% receive a second, and
        ~12% a third, reflecting realistic revolving credit behaviour.

        Args:
            customers_df: Must contain ``customer_id`` and ``annual_income`` columns.

        Raises:
            ValueError: If *customers_df* is empty or missing required columns.
        """
        if customers_df.empty:
            raise ValueError("customers_df cannot be empty.")
        required = {"customer_id", "annual_income"}
        missing  = required - set(customers_df.columns)
        if missing:
            raise ValueError(f"customers_df is missing columns: {missing}")

        loan_rows = self._assign_loans(customers_df)
        total     = len(loan_rows)

        cust_ids   = [r["customer_id"]  for r in loan_rows]
        incomes    = np.array([r["annual_income"] for r in loan_rows], dtype=float)

        purposes   = self._sample(LOAN_CONFIG["purposes"],    total)
        loan_types = self._sample(LOAN_CONFIG["types"],       total)
        terms      = self._sample(LOAN_CONFIG["terms_months"], total)

        loan_amounts  = self._generate_amounts(incomes, purposes, total)
        interest_rates = self._generate_rates(loan_types, terms, total)
        monthly_emis  = calculate_emi(loan_amounts, interest_rates, terms)
        loan_statuses = self._assign_statuses(incomes, monthly_emis, total)
        app_dates     = self._generate_dates(total)

        return pd.DataFrame({
            "loan_id":          [f"LOAN-{i + 1:06d}" for i in range(total)],
            "customer_id":      cust_ids,
            "loan_amount":      loan_amounts,
            "loan_purpose":     purposes,
            "loan_type":        loan_types,
            "loan_term_months": terms,
            "interest_rate":    interest_rates,
            "monthly_emi":      monthly_emis,
            "application_date": app_dates,
            "loan_status":      loan_statuses,
        })

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample(self, cfg: dict, size: int) -> np.ndarray:
        return self.rng.choice(cfg["categories"], size=size, p=cfg["probabilities"])

    def _assign_loans(self, customers_df: pd.DataFrame) -> list[dict]:
        """Expand customers to a flat list of loan applicant records."""
        rows = []
        for rec in customers_df[["customer_id", "annual_income"]].to_dict("records"):
            rows.append(rec)
            roll = self.rng.random()
            if roll < MULTI_LOAN_PROBABILITY:
                rows.append(rec)
                # Smaller chance for a third facility
                if roll < MULTI_LOAN_PROBABILITY * 0.35 and MAX_LOANS_PER_CUSTOMER >= 3:
                    rows.append(rec)
        return rows

    def _generate_amounts(
        self,
        incomes: np.ndarray,
        purposes: np.ndarray,
        total: int,
    ) -> np.ndarray:
        cfg         = LOAN_CONFIG["amount"]
        ratios      = self.rng.uniform(0.15, 0.85, size=total)
        purpose_mult = np.array([self._PURPOSE_AMOUNT_MULTIPLIERS.get(p, 1.0) for p in purposes])
        raw         = incomes * ratios * purpose_mult
        clipped     = np.clip(raw, cfg["min"], cfg["max"])
        return np.round(clipped / 500.0) * 500.0  # rounded to nearest $500

    def _generate_rates(
        self,
        loan_types: np.ndarray,
        terms: np.ndarray,
        total: int,
    ) -> np.ndarray:
        cfg         = LOAN_CONFIG["interest_rate"]
        # Unsecured loans carry a 3.5–7.5% spread over secured
        type_spread = np.where(
            loan_types == "Unsecured",
            self.rng.uniform(3.5, 7.5, size=total),
            0.0,
        )
        # Longer maturities attract a small liquidity premium
        term_spread   = (np.asarray(terms, dtype=float) / 120.0) * 2.5
        random_spread = self.rng.normal(loc=3.0, scale=1.8, size=total)
        raw           = cfg["base_rate"] + type_spread + term_spread + random_spread
        return np.round(np.clip(raw, cfg["min"], cfg["max"]), 2)

    def _assign_statuses(
        self,
        incomes: np.ndarray,
        emis: np.ndarray,
        total: int,
    ) -> np.ndarray:
        # Payment-to-income ratio: if EMI > 45% of gross monthly income, approval drops sharply
        emi_to_income = emis / np.maximum(incomes / 12.0, 1.0)
        approval_prob = np.where(emi_to_income > 0.45, 0.35, 0.88)
        approved      = self.rng.random(size=total) < approval_prob
        return np.where(approved, "Approved", "Rejected")

    def _generate_dates(self, total: int) -> list[str]:
        end_date  = datetime(2026, 11, 20)
        days_back = self.rng.integers(0, 365 * 3, size=total)
        return [(end_date - timedelta(days=int(d))).strftime("%Y-%m-%d") for d in days_back]


def generate_loans(
    customers_df: pd.DataFrame,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Module-level convenience function. Equivalent to ``LoanGenerator(seed).generate(customers_df)``."""
    return LoanGenerator(seed=seed).generate(customers_df=customers_df)


if __name__ == "__main__":
    customers = generate_customers(count=10, seed=42)
    loans     = generate_loans(customers, seed=42)
    print(f"Generated {len(loans)} loans for {len(customers)} customers.")
    print(loans.to_string())