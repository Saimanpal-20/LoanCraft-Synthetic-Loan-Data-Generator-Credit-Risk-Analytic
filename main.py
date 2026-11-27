"""
main.py
-------
LoanCraft command-line entry point and end-to-end pipeline runner.

Executes the full generation, evaluation, validation, visual analytics,
and export workflow in a single coordinated command.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config.settings import DEFAULT_CUSTOMER_COUNT, DEFAULT_RANDOM_SEED
from src.customer_generator import CustomerGenerator
from src.loan_generator import LoanGenerator
from src.credit_risk import CreditRiskEngine
from src.data_validator import DataValidator
from src.data_exporter import DataExporter
from src.data_analyzer import DataAnalyzer


def run_pipeline(
    customer_count: int = DEFAULT_CUSTOMER_COUNT,
    seed: int = DEFAULT_RANDOM_SEED,
    export_formats: Optional[List[str]] = None,
) -> None:
    """Execute complete LoanCraft synthetic portfolio generation and risk pipeline."""
    export_formats = export_formats or ["csv", "parquet"]
    start_time = datetime.now()

    print("=" * 70)
    print("  LoanCraft: Synthetic Loan Data Generator & Credit Risk Analytics")
    print(f"  Execution Time:    {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Target Customers:  {customer_count:,}")
    print(f"  Random Seed:       {seed}")
    print("=" * 70)

    # 1. Customer Generation
    print("\n[Step 1/6] Generating Borrower Demographics...")
    cust_gen = CustomerGenerator(seed=seed)
    customers_df = cust_gen.generate(count=customer_count)
    print(f"  [OK] Generated {len(customers_df):,} customer records.")

    # 2. Loan Facilities
    print("\n[Step 2/6] Generating Loan Facilities & Computing EMIs...")
    loan_gen = LoanGenerator(seed=seed)
    loans_df = loan_gen.generate(customers_df=customers_df)
    unique_custs = customers_df["customer_id"].nunique()
    print(f"  [OK] Generated {len(loans_df):,} loans referencing {unique_custs:,} unique borrowers.")

    # 3. Credit Risk Analytics
    print("\n[Step 3/6] Applying Credit Risk Engine & Default Probability Model...")
    risk_engine = CreditRiskEngine(seed=seed)
    analytics_df = risk_engine.evaluate_portfolio(customers_df=customers_df, loans_df=loans_df)
    print(f"  [OK] Computed credit scores, DTI ratios, and default flags for {len(analytics_df):,} records.")

    # 4. Data Quality Audit
    print("\n[Step 4/6] Running Data Quality Engine (15 Deterministic Checks)...")
    validator = DataValidator()
    report = validator.validate_dataset(customers_df, loans_df, analytics_df)
    report_file = validator.save_report(report)
    summary = report["summary"]
    status_label = "PASSED" if summary["overall_status"] == "PASSED" else "FAILED"
    print(
        f"  [{status_label}] Quality Audit: {summary['passed_checks']}/{summary['total_checks']} checks passed "
        f"({summary['completeness_score_pct']}% completeness)"
    )
    print(f"  [OK] Audit report saved to: output/reports/{report_file.name}")

    # 5. Exploratory Data Analysis & Visualizations
    print("\n[Step 5/6] Generating 12 Portfolio Risk Figures...")
    analyzer = DataAnalyzer()
    kpis = analyzer.compute_summary_statistics(analytics_df)
    charts = analyzer.generate_all_charts(analytics_df)
    print(f"  [OK] Saved {len(charts)} publication-ready figures to output/charts/")

    # 6. Data Export (data/raw & data/processed)
    fmt_str = ", ".join(f.upper() for f in export_formats)
    print(f"\n[Step 6/6] Exporting Datasets to {fmt_str} with Roundtrip Verification...")
    exporter = DataExporter()
    exported = exporter.export_all(
        customers_df=customers_df,
        loans_df=loans_df,
        analytics_df=analytics_df,
        formats=export_formats,
    )
    for ds_name, formats in exported.items():
        sample_path = next(iter(formats.values()))
        folder_label = f"data/{sample_path.parent.name}"
        file_list = ", ".join(p.name for p in formats.values())
        print(f"  [OK] {ds_name:<24} -> {folder_label}/{file_list}")

    elapsed = (datetime.now() - start_time).total_seconds()

    # Executive Portfolio Summary
    print("\n" + "=" * 70)
    print("  EXECUTIVE PORTFOLIO SUMMARY")
    print("=" * 70)
    print(f"  Total Borrowers          : {kpis['total_customers']:,}")
    print(f"  Total Loan Facilities    : {kpis['total_loans']:,}")
    print(f"  Total Portfolio Volume   : ${kpis['total_loan_value']:,.2f}")
    print(f"  Average Loan Facility    : ${kpis['avg_loan_amount']:,.2f}")
    print(f"  Portfolio Approval Rate  : {kpis['approval_rate_pct']:.1f}%")
    print(f"  Average Borrower FICO    : {kpis['avg_credit_score']:.1f}")
    print(f"  Funded Default Rate      : {kpis['default_rate_pct']:.2f}% ({kpis['total_defaults']:,} defaults)")
    print(f"  Average Debt-to-Income   : {kpis['avg_debt_to_income']:.3f}")
    print(f"  Average Interest Rate    : {kpis['avg_interest_rate']:.2f}%")
    print(f"  Total Pipeline Runtime   : {elapsed:.2f} seconds")
    print("=" * 70)
    print("  Pipeline execution complete.")
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="loancraft",
        description="LoanCraft: Synthetic Loan Data Generator & Credit Risk Analytics",
    )
    parser.add_argument(
        "--customers", "-c",
        type=int,
        default=DEFAULT_CUSTOMER_COUNT,
        help=f"Number of synthetic customers to generate (default: {DEFAULT_CUSTOMER_COUNT:,})",
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for deterministic generation (default: {DEFAULT_RANDOM_SEED})",
    )
    parser.add_argument(
        "--formats", "-f",
        nargs="+",
        default=["csv", "parquet"],
        choices=["csv", "parquet"],
        help="Export file formats to produce (default: csv parquet)",
    )
    args = parser.parse_args()
    run_pipeline(
        customer_count=args.customers,
        seed=args.seed,
        export_formats=args.formats,
    )


if __name__ == "__main__":
    main()