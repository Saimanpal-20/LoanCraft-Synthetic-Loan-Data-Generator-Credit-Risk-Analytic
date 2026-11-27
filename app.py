"""
app.py
------
LoanCraft — Interactive Credit Risk & Synthetic Portfolio Analytics Dashboard
Built with Streamlit.  •  Obsidian Gold – Dark Mode
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import base64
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
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LoanCraft | Credit Risk Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Obsidian Gold — Global CSS
# ---------------------------------------------------------------------------
OBSIDIAN_CSS = """
<style>
/* ---- Import Professional Fonts ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ---- Color Palette Variables ---- */
:root {
    --bg-main: #111111;
    --bg-sidebar: #242424;
    --bg-card: #1C1C1C;
    --gold-primary: #D4AF37;
    --gold-secondary: #E5C76B;
    --gold-muted: #49402A;
    --text-primary: #F5F5F4;
    --text-secondary: #BFBFBA;
    --text-dim: #8A8A85;
    --success: #4CAF50;
    --danger: #EF5350;
}

/* ---- Global Background ---- */
.stApp, .main .block-container {
    background-color: var(--bg-main) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--gold-muted) !important;
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--gold-primary) !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em;
}

/* ---- Sidebar Multiselect ---- */
section[data-testid="stSidebar"] .stMultiSelect > div > div {
    background-color: #2A2A2A !important;
    border: 1px solid var(--gold-muted) !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {
    background-color: var(--gold-primary) !important;
    color: #111111 !important;
    border-radius: 4px !important;
    font-weight: 500 !important;
}

/* ---- Header / Title ---- */
.stApp h1 {
    color: var(--gold-primary) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    font-size: 1.9rem !important;
}

/* ---- Metric Cards (KPI) ---- */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1C1C1C 0%, #222222 100%) !important;
    border: 1px solid var(--gold-muted) !important;
    border-radius: 12px !important;
    padding: 18px 20px !important;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.3) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(212, 175, 55, 0.15) !important;
    border-color: var(--gold-secondary) !important;
}
div[data-testid="stMetric"] label {
    color: var(--gold-secondary) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
    font-size: 1.55rem !important;
}

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    background-color: var(--bg-card) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--gold-muted) !important;
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    transition: all 0.2s ease !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--gold-secondary) !important;
    background-color: rgba(212, 175, 55, 0.08) !important;
}
.stTabs [aria-selected="true"] {
    background-color: var(--gold-primary) !important;
    color: #111111 !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, var(--gold-primary) 0%, #C9A42E 100%) !important;
    color: #111111 !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.03em !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 2px 8px rgba(212, 175, 55, 0.25) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--gold-secondary) 0%, var(--gold-primary) 100%) !important;
    box-shadow: 0 4px 16px rgba(212, 175, 55, 0.35) !important;
    transform: translateY(-1px) !important;
}

/* ---- Download Button ---- */
.stDownloadButton > button {
    background: transparent !important;
    color: var(--gold-primary) !important;
    border: 1px solid var(--gold-primary) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(212, 175, 55, 0.1) !important;
    color: var(--gold-secondary) !important;
    border-color: var(--gold-secondary) !important;
}

/* ---- DataFrame / Table ---- */
.stDataFrame, [data-testid="stDataFrame"] {
    border: 1px solid var(--gold-muted) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ---- Slider ---- */
.stSlider [data-baseweb="slider"] [role="slider"] {
    background-color: var(--gold-primary) !important;
}
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {
    color: var(--text-dim) !important;
}

/* ---- Number Input ---- */
.stNumberInput input {
    background-color: #2A2A2A !important;
    border: 1px solid var(--gold-muted) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* ---- Horizontal Rule ---- */
.stApp hr {
    border-color: var(--gold-muted) !important;
    opacity: 0.5 !important;
}

/* ---- Success / Warning ---- */
.stAlert {
    border-radius: 8px !important;
}

/* ---- Subheader ---- */
.stApp h2, .stApp h3 {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

/* ---- Spinner ---- */
.stSpinner > div {
    border-top-color: var(--gold-primary) !important;
}

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-main); }
::-webkit-scrollbar-thumb { background: var(--gold-muted); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--gold-primary); }

/* ---- Hide Streamlit Branding ---- */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background-color: var(--bg-main) !important;
}
</style>
"""

st.markdown(OBSIDIAN_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Matplotlib / Seaborn Dark Theme Configuration
# ---------------------------------------------------------------------------
CHART_BG = "#1C1C1C"
CHART_TEXT = "#F5F5F4"
CHART_GRID = "#333333"
GOLD = "#D4AF37"
GOLD_LIGHT = "#E5C76B"

plt.rcParams.update({
    "figure.facecolor": CHART_BG,
    "axes.facecolor": CHART_BG,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": CHART_TEXT,
    "axes.titlecolor": CHART_TEXT,
    "xtick.color": CHART_TEXT,
    "ytick.color": CHART_TEXT,
    "text.color": CHART_TEXT,
    "grid.color": CHART_GRID,
    "grid.alpha": 0.3,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "font.family": "sans-serif",
    "legend.facecolor": CHART_BG,
    "legend.edgecolor": "#444444",
    "legend.labelcolor": CHART_TEXT,
})
sns.set_theme(style="darkgrid", rc=plt.rcParams)

# Chart color palettes for the Obsidian Gold theme
CHART_PALETTE = ["#D4AF37", "#5B9BD5", "#70AD47", "#ED7D31", "#A855F7", "#00BCD4"]
CHART_PALETTE_MUTED = ["#B8963A", "#4A86B8", "#5E9440", "#CC6A28", "#9043D6", "#009DAA"]


# ---------------------------------------------------------------------------
# Sidebar — Logo & Branding
# ---------------------------------------------------------------------------
LOGO_SVG = """
<div style="display: flex; align-items: center; gap: 12px; padding: 8px 0 20px 0;">
    <div style="
        width: 42px; height: 42px;
        background: linear-gradient(135deg, #D4AF37 0%, #E5C76B 50%, #D4AF37 100%);
        border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 20px; font-weight: 800; color: #111111;
        box-shadow: 0 3px 12px rgba(212, 175, 55, 0.3);
        letter-spacing: -1px;
        font-family: 'Inter', sans-serif;
    ">LC</div>
    <div>
        <div style="
            font-size: 1.3rem; font-weight: 700;
            color: #F5F5F4;
            letter-spacing: -0.02em;
            line-height: 1.1;
            font-family: 'Inter', sans-serif;
        ">LoanCraft</div>
        <div style="
            font-size: 0.65rem;
            color: #8A8A85;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            font-weight: 500;
            margin-top: 2px;
        ">CREDIT ANALYTICS</div>
    </div>
</div>
<div style="
    height: 1px;
    background: linear-gradient(90deg, #D4AF37 0%, transparent 100%);
    margin-bottom: 20px;
"></div>
"""

st.sidebar.markdown(LOGO_SVG, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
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


# Load data
df = load_portfolio_data()

# ---------------------------------------------------------------------------
# Sidebar Filters — Independent Selection
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    '<h3 style="color: #D4AF37; margin-bottom: 4px;">🔍 Portfolio Filters</h3>',
    unsafe_allow_html=True,
)
st.sidebar.caption("Leave empty to include all options")

# Loan Purpose
purposes = sorted(df["loan_purpose"].unique())
selected_purposes = st.sidebar.multiselect(
    "Loan Purpose",
    options=purposes,
    default=[],
    key="filter_purpose",
)

# Risk Tier
tiers = ["Exceptional", "Very Good", "Good", "Fair", "Poor"]
available_tiers = [t for t in tiers if t in df["risk_tier"].unique()]
selected_tiers = st.sidebar.multiselect(
    "Credit Risk Tier",
    options=available_tiers,
    default=[],
    key="filter_tier",
)

# Loan Status
statuses = sorted(df["loan_status"].unique())
selected_statuses = st.sidebar.multiselect(
    "Underwriting Status",
    options=statuses,
    default=[],
    key="filter_status",
)

# Loan Type
loan_types = sorted(df["loan_type"].unique())
selected_types = st.sidebar.multiselect(
    "Facility Collateral",
    options=loan_types,
    default=[],
    key="filter_type",
)

# Apply filters — empty selection = show all (independent filters)
filtered_df = df.copy()

if selected_purposes:
    filtered_df = filtered_df[filtered_df["loan_purpose"].isin(selected_purposes)]
if selected_tiers:
    filtered_df = filtered_df[filtered_df["risk_tier"].isin(selected_tiers)]
if selected_statuses:
    filtered_df = filtered_df[filtered_df["loan_status"].isin(selected_statuses)]
if selected_types:
    filtered_df = filtered_df[filtered_df["loan_type"].isin(selected_types)]

if filtered_df.empty:
    st.warning("⚠️ No records match the selected filters. Please adjust the sidebar filters.")
    st.stop()

# Sidebar — Active Filter Summary
active_count = sum([
    bool(selected_purposes),
    bool(selected_tiers),
    bool(selected_statuses),
    bool(selected_types),
])
st.sidebar.markdown(
    f"""<div style="
        margin-top: 16px; padding: 10px 14px;
        background: rgba(212, 175, 55, 0.08);
        border: 1px solid #49402A;
        border-radius: 8px;
        font-size: 0.8rem; color: #BFBFBA;
    ">
        <span style="color: #D4AF37; font-weight: 600;">{active_count}</span> filter(s) active
        &nbsp;·&nbsp;
        <span style="color: #E5C76B; font-weight: 600;">{len(filtered_df):,}</span> records
    </div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """<div style="margin-bottom: 4px;">
        <h1 style="margin-bottom: 2px;">🏦 LoanCraft</h1>
        <p style="color: #8A8A85; font-size: 0.95rem; margin-top: 0;">
            Interactive financial analytics dashboard for synthetic loan portfolios,
            FICO score distributions, and calibrated default probabilities.
        </p>
    </div>""",
    unsafe_allow_html=True,
)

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
        bars = purpose_vol.plot(kind="barh", color=GOLD, ax=ax)
        ax.set_xlabel("Total Volume ($ in Millions)")
        ax.set_ylabel("")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        st.subheader("Underwriting Decision Breakdown")
        fig, ax = plt.subplots(figsize=(6, 4))
        status_counts = filtered_df["loan_status"].value_counts()
        colors = ["#4CAF50" if s == "Approved" else "#EF5350" for s in status_counts.index]
        wedges, texts, autotexts = ax.pie(
            status_counts.values,
            labels=status_counts.index,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": CHART_TEXT, "fontsize": 9},
        )
        for at in autotexts:
            at.set_fontweight("bold")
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
            bar_colors = [GOLD if v > 5 else CHART_PALETTE[1] for v in tier_default.values]
            bars = ax.bar(tier_default.index, tier_default.values, color=bar_colors, edgecolor="#444444", linewidth=0.5)
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    color=CHART_TEXT,
                    fontsize=9,
                )
            ax.set_ylabel("Default Rate (%)")
            ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_d:
        st.subheader("Debt-to-Income (DTI) Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(filtered_df["debt_to_income"], bins=25, kde=True, color=CHART_PALETTE[1], ax=ax)
        ax.axvline(0.43, color="#EF5350", linestyle="--", linewidth=1.5, label="High Risk (> 0.43)")
        ax.set_xlabel("DTI Ratio")
        ax.legend(facecolor=CHART_BG, edgecolor="#444444", labelcolor=CHART_TEXT)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    col_e, col_f = st.columns(2)

    with col_e:
        st.subheader("Income Distribution by Employment Type")
        fig, ax = plt.subplots(figsize=(7, 4))
        palette = {emp: CHART_PALETTE[i % len(CHART_PALETTE)] for i, emp in enumerate(sorted(filtered_df["employment_type"].unique()))}
        sns.boxplot(
            data=filtered_df,
            x="employment_type",
            y=filtered_df["annual_income"] / 1000.0,
            palette=palette,
            hue="employment_type",
            legend=False,
            ax=ax,
        )
        ax.set_xlabel("Employment Category")
        ax.set_ylabel("Income ($k)")
        plt.xticks(rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_f:
        st.subheader("Borrower Age Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(filtered_df["age"], bins=20, kde=True, color=GOLD_LIGHT, ax=ax)
        ax.set_xlabel("Age (Years)")
        ax.grid(axis="y", alpha=0.2)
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
    st.markdown(
        '<p style="color: #BFBFBA;">Run the full generation & risk evaluation pipeline directly from this interface:</p>',
        unsafe_allow_html=True,
    )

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
        st.success(f"✅ Generated {len(cust_df):,} customers and {len(loans_df):,} loans successfully! Reloading...")
        st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """<div style="
        position: fixed; bottom: 0; left: 0;
        width: inherit; padding: 12px 20px;
        border-top: 1px solid #49402A;
        background: #242424;
        font-size: 0.7rem; color: #8A8A85;
        text-align: center;
    ">
        <span style="color: #D4AF37;">LoanCraft</span> · v1.0 · Credit Risk Analytics Platform
    </div>""",
    unsafe_allow_html=True,
)
