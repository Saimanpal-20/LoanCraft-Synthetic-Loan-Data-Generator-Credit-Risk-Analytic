"""
customer_generator.py
---------------------
Generates synthetic borrower demographic and financial profiles with
statistically realistic correlations — log-normal incomes, education-adjusted
earnings, and logically constrained employment tenure.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config.settings import CUSTOMER_CONFIG, DEFAULT_CUSTOMER_COUNT, DEFAULT_RANDOM_SEED


class CustomerGenerator:
    """Generates reproducible synthetic customer profiles.

    Args:
        seed: Random seed. Pass ``None`` for non-deterministic output.
    """

    # Education-to-income multipliers (relative to Associate baseline)
    _EDUCATION_INCOME_MULTIPLIERS: dict[str, float] = {
        "High School": 0.85,
        "Associate":   1.00,
        "Bachelor":    1.35,
        "Master":      1.70,
        "Doctorate":   2.15,
    }

    def __init__(self, seed: Optional[int] = DEFAULT_RANDOM_SEED) -> None:
        self.seed = seed
        self.rng  = np.random.default_rng(seed)

    def generate(self, count: int = DEFAULT_CUSTOMER_COUNT) -> pd.DataFrame:
        """Generate *count* customer records as a DataFrame.

        Raises:
            ValueError: If *count* is not a positive integer.
        """
        if count <= 0:
            raise ValueError(f"count must be a positive integer, got {count}.")

        ages               = self._generate_ages(count)
        education_levels   = self._sample(CUSTOMER_CONFIG["education_levels"], count)
        employment_types   = self._sample(CUSTOMER_CONFIG["employment_types"], count)
        years_employed     = self._generate_tenure(ages, education_levels, employment_types)
        annual_incomes     = self._generate_incomes(education_levels, years_employed, employment_types, count)

        return pd.DataFrame({
            "customer_id":        [f"CUST-{i + 1:06d}" for i in range(count)],
            "age":                ages,
            "gender":             self._sample(CUSTOMER_CONFIG["genders"], count),
            "marital_status":     self._sample(CUSTOMER_CONFIG["marital_status"], count),
            "education_level":    education_levels,
            "employment_type":    employment_types,
            "annual_income":      annual_incomes,
            "years_employed":     years_employed,
            "residential_status": self._sample(CUSTOMER_CONFIG["residential_status"], count),
            "region":             self._sample(CUSTOMER_CONFIG["regions"], count),
        })

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample(self, cfg: dict, size: int) -> np.ndarray:
        """Weighted random choice from a config dict with 'categories' and 'probabilities'."""
        return self.rng.choice(cfg["categories"], size=size, p=cfg["probabilities"])

    def _generate_ages(self, count: int) -> np.ndarray:
        cfg = CUSTOMER_CONFIG["age"]
        raw = self.rng.normal(loc=cfg["mean"], scale=cfg["std"], size=count)
        return np.clip(raw, cfg["min"], cfg["max"]).astype(int)

    def _generate_tenure(
        self,
        ages: np.ndarray,
        education_levels: np.ndarray,
        employment_types: np.ndarray,
    ) -> np.ndarray:
        """Tenure must satisfy: years_employed <= age - minimum_start_age."""
        tenure = np.zeros(len(ages), dtype=int)
        for i, (age, edu, emp) in enumerate(zip(ages, education_levels, employment_types)):
            if emp == "Unemployed":
                continue
            # Degree holders typically enter the workforce around 22; others at 18
            start_age    = 22 if edu in {"Bachelor", "Master", "Doctorate"} else 18
            max_possible = max(0, int(age) - start_age)
            if max_possible > 0:
                # Beta(1.8, 2.5) skews toward lower tenures, reflecting typical job mobility
                fraction  = self.rng.beta(a=1.8, b=2.5)
                tenure[i] = min(int(fraction * max_possible), max_possible)
        return tenure

    def _generate_incomes(
        self,
        education_levels: np.ndarray,
        years_employed: np.ndarray,
        employment_types: np.ndarray,
        count: int,
    ) -> np.ndarray:
        cfg        = CUSTOMER_CONFIG["income"]
        base       = self.rng.lognormal(mean=cfg["log_mean"], sigma=cfg["log_std"], size=count)
        edu_mult   = np.array([self._EDUCATION_INCOME_MULTIPLIERS[e] for e in education_levels])
        # ~1.8% income growth per year of experience, plateauing after 25 years
        exp_mult   = 1.0 + (np.minimum(years_employed, 25) * 0.018)
        incomes    = base * edu_mult * exp_mult

        # Unemployed borrowers fall back to a minimal welfare-level income range
        for i, emp in enumerate(employment_types):
            if emp == "Unemployed":
                incomes[i] = self.rng.uniform(12_000, 22_000)

        clipped = np.clip(incomes, cfg["min_income"], cfg["max_income"])
        return np.round(clipped, -2)   # rounded to nearest $100


def generate_customers(
    count: int = DEFAULT_CUSTOMER_COUNT,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> pd.DataFrame:
    """Module-level convenience function. Equivalent to ``CustomerGenerator(seed).generate(count)``."""
    return CustomerGenerator(seed=seed).generate(count=count)


if __name__ == "__main__":
    df = generate_customers(count=10, seed=42)
    print(df.to_string())
    print("\n", df[["age", "annual_income", "years_employed"]].describe())