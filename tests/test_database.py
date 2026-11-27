"""
test_database.py - Unit Tests for Optional DatabaseManager Module
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from src.database import DatabaseManager, POSTGRES_SCHEMA_SQL, PORTFOLIO_SQL_QUERIES


class TestDatabaseManager:

    def test_ddl_schema_contains_required_tables_and_keys(self):
        """Ensure PostgreSQL schema defines primary keys, foreign keys, and indexes."""
        schema = DatabaseManager.get_ddl_schema()
        
        assert "CREATE TABLE IF NOT EXISTS customers" in schema
        assert "CREATE TABLE IF NOT EXISTS loans" in schema
        assert "customer_id VARCHAR(20) PRIMARY KEY" in schema
        assert "loan_id VARCHAR(20) PRIMARY KEY" in schema
        assert "FOREIGN KEY (customer_id)" in schema
        assert "REFERENCES customers (customer_id)" in schema

    def test_portfolio_queries_defined(self):
        """Ensure standard analytical SQL queries are accessible."""
        queries = DatabaseManager.get_portfolio_queries()
        assert "portfolio_kpi_summary" in queries
        assert "volume_by_purpose" in queries
        assert "multi_facility_borrowers" in queries
        assert "SELECT" in queries["portfolio_kpi_summary"].upper()

    def test_save_schema_to_disk(self, tmp_path):
        """Verify DDL schema script can be written to disk."""
        db = DatabaseManager()
        target = tmp_path / "test_schema.sql"
        saved = db.save_schema_to_disk(target)
        
        assert saved.exists()
        assert "CREATE TABLE IF NOT EXISTS customers" in saved.read_text(encoding="utf-8")

    def test_graceful_fallback_without_connection_string(self):
        """Ensure load_portfolio returns False without crashing when unconfigured."""
        db = DatabaseManager(connection_uri=None)
        result = db.load_portfolio(pd.DataFrame(), pd.DataFrame())
        assert result is False
