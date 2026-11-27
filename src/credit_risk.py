"""
credit_risk.py
--------------
Synthetic credit risk engine. Computes FICO-like credit scores, DTI ratios,
credit utilization, and default probabilities using a calibrated logistic
sigmoid model — producing realistic ~7-9% portfolio default rates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config.settings import DEFAULT_RANDOM_SEED, RISK_CONFIG


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid: maps any real value to (0, 1). Clipped to prevent overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _assign_risk_tier(scores: np.ndarray) -> list[str]:
    """Map FICO scores to named risk tiers (CFPB standard ranges)."""
    tiers = []
    for s in scores:
        if   s >= 800: tiers.append("Exceptional")
        elif s >= 740: tiers.append("Very Good")
        elif s >= 670: tiers.append("Good")
        elif s >= 580: tiers.append("Fair")
        else:          tiers.append("Poor")
    return tiers


class CreditRiskEngine:
    """Enriches a merged loans+customers dataset with credit risk features.

    Computed features:
        - ``credit_score``       — FICO-scale score (300–850)
        - ``risk_tier``          — Categorical tier from Poor to Exceptional
        - ``debt_to_income``     — Total monthly obligations / gross monthly income
        - ``credit_utilization`` — % of revolving credit in use
        - ``payment_history_pct``— % of on-time historical payments
        - ``previous_defaults``  — Count of prior defaults (0–4)
        - ``outstanding_debt``   — Estimated existing debt balance
        - ``existing_loans``     — Number of open credit lines
        - ``default_probability``— Logistic model output (0–1)
        - ``is_default``         — Realised default flag (approved loans only)

    Args:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: Optional[int] = DEFAULT_RANDOM_SEED) -> None:
        self.seed = seed
        self.rng  = np.random.default_rng(seed)

    def evaluate_portfolio(
        self,
        customers_df: pd.DataFrame,
        loans_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge customers + loans and compute all credit risk features.

        Args:
            customers_df: Output of :func:`generate_customers`.
            loans_df:     Output of :func:`generate_loans`.

        Returns:
            Enriched DataFrame with one row per loan application.

        Raises:
            ValueError: If either input is empty.
        """
        if customers_df.empty or loans_df.empty:
            raise ValueError("customers_df and loans_df cannot be empty.")

        df = loans_df.merge(
            customers_df[[
                "customer_id", "age", "annual_income",
                "years_employed", "education_level", "employment_type",
            ]],
            on="customer_id",
            how="left",
        )

        n               = len(df)
        annual_income   = df["annual_income"].values
        monthly_income  = annual_income / 12.0
        monthly_emi     = df["monthly_emi"].values
        years_employed  = df["years_employed"].values

        payment_history = self._generate_payment_history(n)
        prior_defaults  = self._generate_prior_defaults(payment_history, n)
        utilization     = self._generate_utilization(n)
        existing_loans  = self.rng.integers(0, 7, size=n)
        outstanding_debt = self._generate_outstanding_debt(annual_income, existing_loans, n)

        dti = self._compute_dti(outstanding_debt, monthly_emi, monthly_income)

        credit_scores       = self._compute_credit_scores(payment_history, prior_defaults, utilization, n)
        risk_tiers          = _assign_risk_tier(credit_scores)
        default_probability = self._compute_default_probability(
            credit_scores, dti, prior_defaults, utilization, years_employed, df["loan_type"].values
        )
        is_default = self._realise_defaults(df["loan_status"].values, default_probability, n)

        result = df.copy()
        result["credit_score"]        = credit_scores
        result["risk_tier"]           = risk_tiers
        result["existing_loans"]      = existing_loans
        result["outstanding_debt"]    = outstanding_debt
        result["debt_to_income"]      = dti
        result["payment_history_pct"] = payment_history
        result["previous_defaults"]   = prior_defaults
        result["credit_utilization"]  = utilization
        result["default_probability"] = default_probability
        result["is_default"]          = is_default
        return result

    # ------------------------------------------------------------------
    # Private feature generators
    # ------------------------------------------------------------------

    def _generate_payment_history(self, n: int) -> np.ndarray:
        # Beta(8, 1.5) produces a high-mean (~84%) distribution of on-time payment ratios
        return np.round(self.rng.beta(8.0, 1.5, size=n) * 50.0 + 50.0, 1)

    def _generate_prior_defaults(self, payment_history: np.ndarray, n: int) -> np.ndarray:
        base  = self.rng.poisson(lam=0.25, size=n)
        # Borrowers with poor payment history default more frequently
        boost = np.where(payment_history < 75.0, self.rng.integers(1, 3, size=n), 0)
        return np.clip(base + boost, 0, 4)

    def _generate_utilization(self, n: int) -> np.ndarray:
        # Beta(2.5, 4.0): right-skewed, mean ~38% — matches empirical revolving utilization
        return np.round(self.rng.beta(2.5, 4.0, size=n) * 100.0, 1)

    def _generate_outstanding_debt(
        self,
        annual_income: np.ndarray,
        existing_loans: np.ndarray,
        n: int,
    ) -> np.ndarray:
        multipliers = self.rng.uniform(0.05, 0.65, size=n)
        debt = np.where(
            existing_loans > 0,
            np.round(annual_income * multipliers * (existing_loans / 4.0), -2),
            0.0,
        )
        return np.clip(debt, 0.0, 150_000.0)

    def _compute_dti(
        self,
        outstanding_debt: np.ndarray,
        monthly_emi: np.ndarray,
        monthly_income: np.ndarray,
    ) -> np.ndarray:
        # 3.5% of outstanding balance = estimated minimum monthly service payment
        existing_obligations = outstanding_debt * 0.035
        total_monthly_debt   = existing_obligations + monthly_emi
        return np.round(total_monthly_debt / np.maximum(monthly_income, 1.0), 3)

    def _compute_credit_scores(
        self,
        payment_history: np.ndarray,
        prior_defaults: np.ndarray,
        utilization: np.ndarray,
        n: int,
    ) -> np.ndarray:
        cfg = RISK_CONFIG["credit_score"]
        noise         = self.rng.normal(0, 30, size=n)
        history_boost = (payment_history - 80.0) * 3.5        # +/- up to ~100 pts
        default_hit   = prior_defaults * 55.0                  # -55 pts per prior default
        util_hit      = np.maximum(0.0, utilization - 30.0) * 1.3  # -1.3 pts per % above 30%
        raw           = cfg["mean"] + history_boost - default_hit - util_hit + noise
        return np.clip(raw, cfg["min"], cfg["max"]).astype(int)

    def _compute_default_probability(
        self,
        credit_scores: np.ndarray,
        dti: np.ndarray,
        prior_defaults: np.ndarray,
        utilization: np.ndarray,
        years_employed: np.ndarray,
        loan_types: np.ndarray,
    ) -> np.ndarray:
        # Logistic model — intercept calibrated to ~8% portfolio default rate
        intercept      = -2.35
        score_term     = ((credit_scores - 680.0) / 100.0) * -1.25
        dti_term       = (dti - 0.38) * 2.80
        defaults_term  = prior_defaults * 0.85
        util_term      = ((utilization - 35.0) / 100.0) * 1.4
        tenure_term    = (np.minimum(years_employed, 20) / 10.0) * -0.35
        # Unsecured loans carry structurally higher loss rates
        security_term  = np.where(loan_types == "Unsecured", 0.40, -0.20)

        logit = intercept + score_term + dti_term + defaults_term + util_term + tenure_term + security_term
        return np.round(sigmoid(logit), 4)

    def _realise_defaults(
        self,
        loan_statuses: np.ndarray,
        default_probability: np.ndarray,
        n: int,
    ) -> np.ndarray:
        # Only funded (Approved) loans can default
        rolls = self.rng.random(size=n)
        return np.where(
            (loan_statuses == "Approved") & (rolls < default_probability),
            1,
            0,
        )


def evaluate_credit_risk(
    customers_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Module-level convenience function. Equivalent to ``CreditRiskEngine(seed).evaluate_portfolio(...)``."""
    return CreditRiskEngine(seed=seed).evaluate_portfolio(customers_df, loans_df)


if __name__ == "__main__":
    from src.customer_generator import generate_customers
    from src.loan_generator import generate_loans

    customers = generate_customers(count=200, seed=42)
    loans     = generate_loans(customers, seed=42)
    portfolio = evaluate_credit_risk(customers, loans, seed=42)

    approved = portfolio[portfolio["loan_status"] == "Approved"]
    print(f"Approved loans : {len(approved)}")
    print(f"Default rate   : {approved['is_default'].mean():.2%}")
    print(f"Avg credit score: {approved['credit_score'].mean():.1f}")