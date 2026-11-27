"""
app.py
------
LoanCraft — Interactive Credit Risk & Synthetic Portfolio Analytics Dashboard
Built with Streamlit.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from config.settings import (
    CHARTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from src.customer_generator import generate_customers
from src.loan_generator import generate_loans
from src.credit_risk import evaluate_credit_risk
from src.data_validator import DataValidator
from src.data_exporter import DataExporter

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LoanCraft | Credit Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams["font.size"] = 9
plt.rcParams["axes.titlesize"] = 11


@st.cache_data(show_spinner=False)
def load_portfolio_data() -> pd.DataFrame:
    """Load the processed credit risk portfolio dataset from disk."""
    parquet_path = PROCESSED_DATA_DIR / "credit_risk_portfolio.parquet"
    csv_path = PROCESSED_DATA_DIR / "credit_risk_portfolio.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    elif csv_path.exists():
        return pd.read_csv(csv_path)
    else:
        # Fallback: generate small portfolio on the fly if files not yet created
        cust = generate_customers(count=1000, seed=42)
        loans = generate_loans(cust, seed=42)
        return evaluate_credit_risk(cust, loans, seed=42)


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("🏦 LoanCraft: Credit Risk & Loan Analytics")
st.markdown(
    "Interactive financial analytics dashboard for synthetic loan portfolios, "
    "FICO score distributions, and calibrated default probabilities."
)

# Load data
df = load_portfolio_data()

# ---------------------------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------------------------
st.sidebar.header("🔍 Portfolio Filters")

# Loan Purpose
purposes = sorted(df["loan_purpose"].unique())
selected_purposes = st.sidebar.multiselect(
    "Loan Purpose",
    options=purposes,
    default=purposes,
)

# Risk Tier
tiers = ["Exceptional", "Very Good", "Good", "Fair", "Poor"]
available_tiers = [t for t in tiers if t in df["risk_tier"].unique()]
selected_tiers = st.sidebar.multiselect(
    "Credit Risk Tier",
    options=available_tiers,
    default=available_tiers,
)

# Loan Status
statuses = sorted(df["loan_status"].unique())
selected_statuses = st.sidebar.multiselect(
    "Underwriting Status",
    options=statuses,
    default=statuses,
)

# Loan Type
loan_types = sorted(df["loan_type"].unique())
selected_types = st.sidebar.multiselect(
    "Facility Collateral",
    options=loan_types,
    default=loan_types,
)

# Apply filters
filtered_df = df[
    (df["loan_purpose"].isin(selected_purposes))
    & (df["risk_tier"].isin(selected_tiers))
    & (df["loan_status"].isin(selected_statuses))
    & (df["loan_type"].isin(selected_types))
]

if filtered_df.empty:
    st.warning("⚠️ No records match the selected filters. Please adjust the sidebar filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Top Executive KPI Cards
# ---------------------------------------------------------------------------
approved_df = filtered_df[filtered_df["loan_status"] == "Approved"]
total_borrowers = filtered_df["customer_id"].nunique()
total_loans = len(filtered_df)
total_volume = filtered_df["loan_amount"].sum()
approval_rate = (len(approved_df) / max(total_loans, 1)) * 100.0
avg_fico = filtered_df["credit_score"].mean()
default_rate = (approved_df["is_default"].mean() * 100.0) if not approved_df.empty else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Unique Borrowers", f"{total_borrowers:,}")
col2.metric("Portfolio Volume", f"${total_volume / 1e6:.2f}M")
col3.metric("Approval Rate", f"{approval_rate:.1f}%")
col4.metric("Average FICO", f"{avg_fico:.0f}")
col5.metric("Funded Default Rate", f"{default_rate:.2f}%")

st.markdown("---")

# ---------------------------------------------------------------------------
# Tabbed Analytical Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Portfolio Overview",
    "🎯 Credit Risk & Default",
    "👥 Borrower Demographics",
    "📑 Data Explorer",
    "⚡ Generate New Data",
])

with tab1:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Loan Volume by Purpose")
        fig, ax = plt.subplots(figsize=(7, 4))
        purpose_vol = (
            filtered_df.groupby("loan_purpose")["loan_amount"].sum().sort_values(ascending=True) / 1e6
        )
        purpose_vol.plot(kind="barh", color="#1976d2", ax=ax)
        ax.set_xlabel("Total Volume ($ in Millions)")
        ax.set_ylabel("")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        st.subheader("Underwriting Decision Breakdown")
        fig, ax = plt.subplots(figsize=(6, 4))
        status_counts = filtered_df["loan_status"].value_counts()
        colors = ["#2e7d32" if s == "Approved" else "#c62828" for s in status_counts.index]
        ax.pie(status_counts.values, labels=status_counts.index, colors=colors, autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab2:
    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Default Rate by FICO Risk Tier")
        fig, ax = plt.subplots(figsize=(7, 4))
        if not approved_df.empty:
            tier_default = approved_df.groupby("risk_tier", observed=False)["is_default"].mean() * 100.0
            tier_order = [t for t in tiers if t in tier_default.index]
            tier_default = tier_default.reindex(tier_order)
            bars = ax.bar(tier_default.index, tier_default.values, color="#e65100")
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontweight="bold")
            ax.set_ylabel("Default Rate (%)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_d:
        st.subheader("Debt-to-Income (DTI) Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(filtered_df["debt_to_income"], bins=25, kde=True, color="#00838f", ax=ax)
        ax.axvline(0.43, color="#d32f2f", linestyle="--", label="High Risk (> 0.43)")
        ax.set_xlabel("DTI Ratio")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    col_e, col_f = st.columns(2)

    with col_e:
        st.subheader("Income Distribution by Employment Type")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(
            data=filtered_df,
            x="employment_type",
            y=filtered_df["annual_income"] / 1000.0,
            palette="Greens_r",
            hue="employment_type",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Employment Category")
        ax.set_ylabel("Income ($k)")
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_f:
        st.subheader("Borrower Age Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(filtered_df["age"], bins=20, kde=True, color="#5c6bc0", ax=ax)
        ax.set_xlabel("Age (Years)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab4:
    st.subheader(f"Filtered Records ({len(filtered_df):,} facilities)")
    display_cols = [
        "loan_id", "customer_id", "loan_amount", "loan_purpose",
        "loan_type", "interest_rate", "monthly_emi", "credit_score",
        "risk_tier", "debt_to_income", "loan_status", "is_default"
    ]
    st.dataframe(filtered_df[display_cols].head(200), use_container_width=True)

    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv_data,
        file_name="filtered_loan_portfolio.csv",
        mime="text/csv",
    )

with tab5:
    st.subheader("Generate Fresh Synthetic Portfolio")
    st.markdown("Run the full generation & risk evaluation pipeline directly from this interface:")

    gen_col1, gen_col2 = st.columns(2)
    with gen_col1:
        new_cust_count = st.slider("Borrower Count", min_value=1000, max_value=25000, value=5000, step=1000)
    with gen_col2:
        new_seed = st.number_input("Random Seed", value=42, step=1)

    if st.button("🚀 Run Generation Pipeline"):
        with st.spinner("Generating customer profiles, loan facilities, and credit risk models..."):
            cust_df = generate_customers(count=new_cust_count, seed=new_seed)
            loans_df = generate_loans(cust_df, seed=new_seed)
            risk_df = evaluate_credit_risk(cust_df, loans_df, seed=new_seed)

            # Validate
            validator = DataValidator()
            report = validator.validate_dataset(cust_df, loans_df, risk_df)
            validator.save_report(report)

            # Export
            exporter = DataExporter()
            exporter.export_all(cust_df, loans_df, risk_df, formats=["csv", "parquet"])

            st.cache_data.clear()
        pip
        install
        streamlit
        st.success(f"✅ Generated {len(cust_df):,} customers and {len(loans_df):,} loans successfully! Reloading...")
        st.rerun()