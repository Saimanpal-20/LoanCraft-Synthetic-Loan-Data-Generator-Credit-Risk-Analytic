"""
data_analyzer.py
----------------
Statistical analysis and portfolio visualization engine for LoanCraft.
Generates 12 publication-quality risk and demographic charts using
Matplotlib and Seaborn with a headless backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

# Non-interactive backend to ensure reliable execution in scripts and headless environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import CHARTS_DIR

# Clean visualization defaults
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10


class DataAnalyzer:
    """Computes high-level portfolio KPIs and renders standard credit risk charts.

    Args:
        output_dir: Destination folder for exported image files.
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = Path(output_dir or CHARTS_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate high-level portfolio overview metrics."""
        if df.empty:
            return {}

        total_customers = int(df["customer_id"].nunique())
        total_loans = len(df)
        total_loan_amount = float(df["loan_amount"].sum())
        avg_loan_amount = float(df["loan_amount"].mean())
        avg_credit_score = float(df["credit_score"].mean()) if "credit_score" in df.columns else 0.0

        approved_mask = df["loan_status"] == "Approved"
        approval_rate = float(approved_mask.mean() * 100.0)

        if "is_default" in df.columns and approved_mask.sum() > 0:
            default_rate = float(df.loc[approved_mask, "is_default"].mean() * 100.0)
            total_defaults = int(df.loc[approved_mask, "is_default"].sum())
        else:
            default_rate = 0.0
            total_defaults = 0

        avg_dti = float(df["debt_to_income"].mean()) if "debt_to_income" in df.columns else 0.0
        avg_interest_rate = float(df["interest_rate"].mean())

        return {
            "total_customers": total_customers,
            "total_loans": total_loans,
            "total_loan_value": total_loan_amount,
            "avg_loan_amount": avg_loan_amount,
            "avg_credit_score": avg_credit_score,
            "approval_rate_pct": approval_rate,
            "default_rate_pct": default_rate,
            "total_defaults": total_defaults,
            "avg_debt_to_income": avg_dti,
            "avg_interest_rate": avg_interest_rate,
        }

    # ----------------------------------------------------------------------
    # Visualizations
    # ----------------------------------------------------------------------

    def plot_age_distribution(self, df: pd.DataFrame) -> Path:
        """Borrower age distribution with density curve."""
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(df["age"], bins=25, kde=True, color="#2b5c8f", ax=ax)
        ax.set_title("Borrower Age Distribution", fontweight="bold")
        ax.set_xlabel("Age (Years)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        out = self.output_dir / "01_age_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_income_distribution(self, df: pd.DataFrame) -> Path:
        """Annual income distribution showing expected right-skew."""
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.histplot(df["annual_income"] / 1000.0, bins=35, kde=True, color="#2e7d32", ax=ax)
        ax.set_title("Borrower Annual Income Distribution ($k)", fontweight="bold")
        ax.set_xlabel("Annual Income ($ in Thousands)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        out = self.output_dir / "02_income_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_credit_score_distribution(self, df: pd.DataFrame) -> Path:
        """Credit score distribution with regulatory tier boundaries."""
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sns.histplot(df["credit_score"], bins=30, kde=True, color="#4a148c", ax=ax)
        ax.axvline(580, color="#d32f2f", linestyle="--", label="Poor (< 580)")
        ax.axvline(670, color="#f57c00", linestyle="--", label="Fair (< 670)")
        ax.axvline(740, color="#fbc02d", linestyle="--", label="Good (< 740)")
        ax.axvline(800, color="#388e3c", linestyle="--", label="Very Good (< 800)")
        ax.set_title("Credit Score Distribution with FICO Risk Tiers", fontweight="bold")
        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Count")
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        out = self.output_dir / "03_credit_score_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_loan_amount_distribution(self, df: pd.DataFrame) -> Path:
        """Loan amounts grouped by underlying loan purpose."""
        fig, ax = plt.subplots(figsize=(10, 5))
        order = df.groupby("loan_purpose")["loan_amount"].median().sort_values(ascending=False).index
        sns.boxplot(
            data=df,
            x="loan_purpose",
            y="loan_amount",
            order=order,
            palette="Blues_r",
            hue="loan_purpose",
            legend=False,
            ax=ax,
        )
        ax.set_title("Loan Amount Distribution by Facility Purpose", fontweight="bold")
        ax.set_xlabel("Loan Purpose")
        ax.set_ylabel("Principal Amount ($)")
        plt.xticks(rotation=25, ha="right")
        fig.tight_layout()
        out = self.output_dir / "04_loan_amount_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_loan_purpose_analysis(self, df: pd.DataFrame) -> Path:
        """Application volume by loan purpose."""
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        counts = df["loan_purpose"].value_counts()
        sns.barplot(
            x=counts.values,
            y=counts.index,
            palette="viridis",
            hue=counts.index,
            legend=False,
            ax=ax,
        )
        ax.set_title("Loan Application Volume by Purpose", fontweight="bold")
        ax.set_xlabel("Total Applications")
        ax.set_ylabel("Purpose")
        fig.tight_layout()
        out = self.output_dir / "05_loan_purpose_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_loan_approval_status(self, df: pd.DataFrame) -> Path:
        """Approval vs. rejection breakdown with percentages."""
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df["loan_status"].value_counts()
        colors = ["#2e7d32" if s == "Approved" else "#c62828" for s in counts.index]
        bars = ax.bar(counts.index, counts.values, color=colors, width=0.5)
        for bar in bars:
            height = bar.get_height()
            pct = (height / len(df)) * 100.0
            ax.annotate(
                f"{height:,}\n({pct:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, height / 2),
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
        ax.set_title("Underwriting Decision Breakdown", fontweight="bold")
        ax.set_ylabel("Applications")
        fig.tight_layout()
        out = self.output_dir / "06_loan_approval_status.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_default_rate_by_risk_tier(self, df: pd.DataFrame) -> Path:
        """Empirical default rates across credit score risk tiers."""
        fig, ax = plt.subplots(figsize=(8, 4.5))
        approved = df[df["loan_status"] == "Approved"]
        tier_order = ["Exceptional", "Very Good", "Good", "Fair", "Poor"]
        tier_stats = (
            approved.groupby("risk_tier", observed=False)["is_default"]
            .mean()
            .reindex(tier_order)
            * 100.0
        )

        bars = ax.bar(tier_stats.index, tier_stats.values, color="#e65100", width=0.55)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax.set_title("Empirical Default Rate by FICO Risk Tier", fontweight="bold")
        ax.set_ylabel("Default Rate (%)")
        ax.set_ylim(0, max(tier_stats.values, default=1.0) * 1.25)
        fig.tight_layout()
        out = self.output_dir / "07_default_rate_by_tier.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_employment_category_analysis(self, df: pd.DataFrame) -> Path:
        """Annual income distribution by employment category."""
        fig, ax = plt.subplots(figsize=(9, 4.5))
        order = df.groupby("employment_type")["annual_income"].median().sort_values(ascending=False).index
        sns.boxplot(
            data=df,
            x="employment_type",
            y=df["annual_income"] / 1000.0,
            order=order,
            palette="Greens_r",
            hue="employment_type",
            legend=False,
            ax=ax,
        )
        ax.set_title("Annual Income by Employment Type ($k)", fontweight="bold")
        ax.set_xlabel("Employment Category")
        ax.set_ylabel("Annual Income ($ in Thousands)")
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        out = self.output_dir / "08_employment_income_analysis.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_dti_analysis(self, df: pd.DataFrame) -> Path:
        """Debt-to-Income (DTI) distribution with benchmark risk thresholds."""
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sns.histplot(df["debt_to_income"], bins=35, kde=True, color="#00838f", ax=ax)
        ax.axvline(0.30, color="#388e3c", linestyle="--", label="Low Risk (< 0.30)")
        ax.axvline(0.43, color="#f57c00", linestyle="--", label="Moderate Risk (< 0.43)")
        ax.axvline(0.50, color="#d32f2f", linestyle="--", label="High Risk (> 0.50)")
        ax.set_title("Debt-to-Income (DTI) Ratio Distribution", fontweight="bold")
        ax.set_xlabel("Debt-to-Income Ratio")
        ax.set_ylabel("Count")
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        out = self.output_dir / "09_debt_to_income_distribution.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_credit_score_vs_default(self, df: pd.DataFrame) -> Path:
        """Credit score versus calibrated default probability scatter."""
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        sample = df.sample(min(1000, len(df)), random_state=42)
        scatter = ax.scatter(
            sample["credit_score"],
            sample["default_probability"] * 100.0,
            c=sample["debt_to_income"],
            cmap="viridis",
            alpha=0.6,
            edgecolors="none",
        )
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Debt-to-Income (DTI)")
        ax.set_title("Credit Score vs. Modeled Default Probability", fontweight="bold")
        ax.set_xlabel("Credit Score")
        ax.set_ylabel("Default Probability (%)")
        fig.tight_layout()
        out = self.output_dir / "10_score_vs_default_prob.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_loan_type_portfolio(self, df: pd.DataFrame) -> Path:
        """Breakdown of loan collateral type against underwriting outcome."""
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.countplot(
            data=df,
            x="loan_type",
            hue="loan_status",
            palette=["#2e7d32", "#c62828"],
            ax=ax,
        )
        ax.set_title("Loan Facility Collateral vs. Decision", fontweight="bold")
        ax.set_xlabel("Loan Type")
        ax.set_ylabel("Count")
        ax.legend(title="Status", frameon=True)
        fig.tight_layout()
        out = self.output_dir / "11_loan_type_portfolio.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def plot_correlation_heatmap(self, df: pd.DataFrame) -> Path:
        """Correlation matrix across all continuous financial variables."""
        numeric_cols = [
            "age", "annual_income", "years_employed", "loan_amount",
            "loan_term_months", "interest_rate", "monthly_emi",
            "credit_score", "debt_to_income", "payment_history_pct",
            "previous_defaults", "credit_utilization", "default_probability",
        ]
        available_cols = [c for c in numeric_cols if c in df.columns]
        corr = df[available_cols].corr()

        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Financial Risk Metrics Correlation Matrix", fontweight="bold", pad=12)
        fig.tight_layout()
        out = self.output_dir / "12_correlation_heatmap.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out

    def generate_all_charts(self, df: pd.DataFrame) -> Dict[str, Path]:
        """Generate and save all 12 analytical figures."""
        return {
            "01_age_distribution": self.plot_age_distribution(df),
            "02_income_distribution": self.plot_income_distribution(df),
            "03_credit_score_distribution": self.plot_credit_score_distribution(df),
            "04_loan_amount_distribution": self.plot_loan_amount_distribution(df),
            "05_loan_purpose_distribution": self.plot_loan_purpose_analysis(df),
            "06_loan_approval_status": self.plot_loan_approval_status(df),
            "07_default_rate_by_tier": self.plot_default_rate_by_risk_tier(df),
            "08_employment_income_analysis": self.plot_employment_category_analysis(df),
            "09_debt_to_income_distribution": self.plot_dti_analysis(df),
            "10_score_vs_default_prob": self.plot_credit_score_vs_default(df),
            "11_loan_type_portfolio": self.plot_loan_type_portfolio(df),
            "12_correlation_heatmap": self.plot_correlation_heatmap(df),
        }