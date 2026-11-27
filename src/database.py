"""
database.py
-----------
Optional PostgreSQL integration for LoanCraft. Defines clean DDL schemas,
standard analytical queries, and a graceful connection helper. The rest of
the application works without any database — this module just adds persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# DDL — PostgreSQL schema
# ---------------------------------------------------------------------------

POSTGRES_SCHEMA_SQL = """-- LoanCraft Relational Database Schema (PostgreSQL)

-- 1. Customers Table (Primary Key: customer_id)
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    age INT NOT NULL CHECK (age >= 18 AND age <= 100),
    gender VARCHAR(20) NOT NULL,
    marital_status VARCHAR(20) NOT NULL,
    education_level VARCHAR(30) NOT NULL,
    employment_type VARCHAR(30) NOT NULL,
    annual_income NUMERIC(12, 2) NOT NULL CHECK (annual_income >= 0),
    years_employed INT NOT NULL CHECK (years_employed >= 0),
    residential_status VARCHAR(30) NOT NULL,
    region VARCHAR(30) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Loans Table (Primary Key: loan_id, Foreign Key: customer_id)
CREATE TABLE IF NOT EXISTS loans (
    loan_id VARCHAR(20) PRIMARY KEY,
    customer_id VARCHAR(20) NOT NULL,
    loan_amount NUMERIC(12, 2) NOT NULL CHECK (loan_amount > 0),
    loan_purpose VARCHAR(50) NOT NULL,
    loan_type VARCHAR(20) NOT NULL,
    loan_term_months INT NOT NULL CHECK (loan_term_months > 0),
    interest_rate NUMERIC(5, 2) NOT NULL CHECK (interest_rate >= 0),
    monthly_emi NUMERIC(12, 2) NOT NULL CHECK (monthly_emi > 0),
    application_date DATE NOT NULL,
    loan_status VARCHAR(20) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_loan_customer
        FOREIGN KEY (customer_id)
        REFERENCES customers (customer_id)
        ON DELETE CASCADE
);

-- Indexes for Query Performance
CREATE INDEX IF NOT EXISTS idx_loans_customer_id ON loans (customer_id);
CREATE INDEX IF NOT EXISTS idx_loans_status ON loans (loan_status);
CREATE INDEX IF NOT EXISTS idx_customers_income ON customers (annual_income);
"""

# ---------------------------------------------------------------------------
# Canned analytical SQL queries
# ---------------------------------------------------------------------------

PORTFOLIO_SQL_QUERIES: Dict[str, str] = {
    "portfolio_kpi_summary": """
        -- Overall Portfolio Metrics
        SELECT 
            COUNT(DISTINCT l.customer_id) AS total_borrowers,
            COUNT(l.loan_id) AS total_loans,
            ROUND(SUM(l.loan_amount), 2) AS total_volume_usd,
            ROUND(AVG(l.loan_amount), 2) AS avg_loan_size_usd,
            ROUND(AVG(l.interest_rate), 2) AS avg_interest_rate_pct,
            ROUND(100.0 * COUNT(CASE WHEN l.loan_status = 'Approved' THEN 1 END) / COUNT(*), 2) AS approval_rate_pct
        FROM loans l;
    """,
    "volume_by_purpose": """
        -- Loan Volume and Approval Rate by Purpose
        SELECT 
            loan_purpose,
            COUNT(*) AS total_applications,
            ROUND(SUM(loan_amount), 2) AS total_principal_usd,
            ROUND(100.0 * COUNT(CASE WHEN loan_status = 'Approved' THEN 1 END) / COUNT(*), 2) AS approval_rate_pct,
            ROUND(AVG(interest_rate), 2) AS avg_interest_rate
        FROM loans
        GROUP BY loan_purpose
        ORDER BY total_principal_usd DESC;
    """,
    "multi_facility_borrowers": """
        -- Borrowers Holding Multiple Active Facilities
        SELECT 
            c.customer_id,
            c.annual_income,
            c.employment_type,
            COUNT(l.loan_id) AS loan_count,
            SUM(l.loan_amount) AS total_borrowed,
            SUM(l.monthly_emi) AS total_monthly_emi
        FROM customers c
        JOIN loans l ON c.customer_id = l.customer_id
        WHERE l.loan_status = 'Approved'
        GROUP BY c.customer_id, c.annual_income, c.employment_type
        HAVING COUNT(l.loan_id) > 1
        ORDER BY total_borrowed DESC
        LIMIT 10;
    """,
}


# ---------------------------------------------------------------------------
# DatabaseManager
# ---------------------------------------------------------------------------

class DatabaseManager:
    """Optional PostgreSQL integration.

    Without a ``connection_uri``, this class still provides DDL and query
    constants for documentation and schema export — the pipeline never crashes.

    Args:
        connection_uri: SQLAlchemy-compatible Postgres URI, e.g.
            ``postgresql://user:pw@localhost:5432/loancraft``. Optional.
    """

    def __init__(self, connection_uri: Optional[str] = None) -> None:
        self.connection_uri = connection_uri

    @staticmethod
    def get_ddl_schema() -> str:
        """Return the full PostgreSQL CREATE TABLE DDL."""
        return POSTGRES_SCHEMA_SQL

    @staticmethod
    def get_portfolio_queries() -> Dict[str, str]:
        """Return the canned analytics SQL query library."""
        return PORTFOLIO_SQL_QUERIES

    def save_schema_to_disk(self, target_path: Optional[Path] = None) -> Path:
        """Write the DDL to *target_path* (defaults to ``output/reports/schema.sql``)."""
        from config.settings import REPORTS_DIR
        path = Path(target_path or (REPORTS_DIR / "schema.sql"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(POSTGRES_SCHEMA_SQL, encoding="utf-8")
        return path

    def load_portfolio(
        self,
        customers_df: pd.DataFrame,
        loans_df: pd.DataFrame,
    ) -> bool:
        """Bulk-load DataFrames into PostgreSQL if a connection URI is configured.

        Returns:
            ``True`` on success, ``False`` if no URI is set or the connection fails.
        """
        if not self.connection_uri:
            print("[INFO] No PostgreSQL connection URI configured — database load skipped.")
            return False

        try:
            from sqlalchemy import create_engine
            engine = create_engine(self.connection_uri)
            with engine.connect() as conn:
                customers_df.to_sql("customers", con=conn, if_exists="append", index=False)
                loans_df.to_sql("loans",         con=conn, if_exists="append", index=False)
            print("[OK] Data loaded into PostgreSQL successfully.")
            return True
        except ImportError:
            print("[INFO] SQLAlchemy not installed — database load skipped.")
            return False
        except Exception as exc:
            print(f"[WARNING] PostgreSQL connection failed: {exc}")
            return False