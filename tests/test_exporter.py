"""
test_exporter.py - Unit Tests for DataExporter Engine (CSV & Parquet)
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from src.customer_generator import generate_customers
from src.loan_generator import generate_loans
from src.data_exporter import DataExporter


class TestDataExporter:

    @pytest.fixture
    def sample_data(self):
        cust_df = generate_customers(count=100, seed=42)
        loans_df = generate_loans(cust_df, seed=42)
        return cust_df, loans_df

    def test_csv_export_and_readback(self, sample_data, tmp_path):
        """Verify CSV export and roundtrip read-back verification."""
        cust_df, _ = sample_data
        exporter = DataExporter(default_output_dir=tmp_path)
        
        paths = exporter.export_dataset(cust_df, "test_customers", formats=["csv"])
        csv_path = paths["csv"]
        
        assert csv_path.exists()
        assert csv_path.stat().st_size > 0
        
        # Read back
        read_df = pd.read_csv(csv_path)
        assert len(read_df) == len(cust_df)
        assert list(read_df.columns) == list(cust_df.columns)

    def test_parquet_export_and_readback(self, sample_data, tmp_path):
        """Verify Parquet export with PyArrow and roundtrip read-back verification."""
        cust_df, _ = sample_data
        exporter = DataExporter(default_output_dir=tmp_path)
        
        paths = exporter.export_dataset(cust_df, "test_customers", formats=["parquet"])
        parquet_path = paths["parquet"]
        
        assert parquet_path.exists()
        assert parquet_path.stat().st_size > 0
        
        # Read back via pyarrow
        read_df = pd.read_parquet(parquet_path, engine="pyarrow")
        assert len(read_df) == len(cust_df)
        assert list(read_df.columns) == list(cust_df.columns)
        
        # Compare numeric precision
        pd.testing.assert_series_equal(read_df["annual_income"], cust_df["annual_income"])

    def test_export_all_creates_both_formats(self, sample_data, tmp_path):
        """Verify export_all writes both CSV and Parquet files for customers and loans."""
        cust_df, loans_df = sample_data
        exporter = DataExporter(default_output_dir=tmp_path)
        
        results = exporter.export_all(cust_df, loans_df, formats=["csv", "parquet"])
        
        assert "customers" in results
        assert "loans" in results
        assert "csv" in results["customers"]
        assert "parquet" in results["customers"]
        assert "csv" in results["loans"]
        assert "parquet" in results["loans"]

    def test_unsupported_format_raises_error(self, sample_data, tmp_path):
        """Verify requesting an unsupported format (e.g. 'xlsx') raises ValueError."""
        cust_df, _ = sample_data
        exporter = DataExporter(default_output_dir=tmp_path)
        with pytest.raises(ValueError, match="Unsupported export format"):
            exporter.export_dataset(cust_df, "test", formats=["xlsx"])

    def test_empty_dataframe_raises_error(self, tmp_path):
        """Verify attempting to export an empty DataFrame raises ValueError."""
        empty_df = pd.DataFrame()
        exporter = DataExporter(default_output_dir=tmp_path)
        with pytest.raises(ValueError, match="Cannot export empty DataFrame"):
            exporter.export_dataset(empty_df, "empty_test")
