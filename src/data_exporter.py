"""
data_exporter.py
----------------
Exports DataFrames to CSV and Apache Parquet with immediate roundtrip
read-back verification. Parquet uses Snappy compression via PyArrow for
high throughput and compact storage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR


class DataExporter:
    """Exports datasets to disk and verifies the written files are readable.

    Raw datasets (customers, loans) are routed to ``data/raw/``.
    Analytical datasets (credit risk portfolio) are routed to ``data/processed/``.

    Args:
        default_output_dir: Optional override directory.
    """

    SUPPORTED_FORMATS = {"csv", "parquet"}

    def __init__(self, default_output_dir: Optional[Path] = None) -> None:
        self.raw_dir = Path(default_output_dir) if default_output_dir else Path(RAW_DATA_DIR)
        self.processed_dir = Path(default_output_dir) if default_output_dir else Path(PROCESSED_DATA_DIR)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def export_dataset(
        self,
        df: pd.DataFrame,
        base_filename: str,
        formats: Optional[List[str]] = None,
        target_dir: Optional[Path] = None,
        verify: bool = True,
    ) -> Dict[str, Path]:
        """Write *df* to one or more formats and optionally verify roundtrip integrity.

        Args:
            df:            DataFrame to export (must be non-empty).
            base_filename: Filename stem without extension, e.g. ``'customers'``.
            formats:       Formats to write; defaults to ``['csv', 'parquet']``.
            target_dir:    Override destination directory.
            verify:        Immediately read back each file and check shape.

        Returns:
            Mapping of format name to written file path.

        Raises:
            ValueError: If *df* is empty or an unsupported format is requested.
        """
        if df.empty:
            raise ValueError(f"Cannot export empty DataFrame for '{base_filename}'.")

        formats     = [f.lower().strip() for f in (formats or ["csv", "parquet"])]
        destination = Path(target_dir or self.raw_dir)
        destination.mkdir(parents=True, exist_ok=True)

        expected_rows, expected_cols = df.shape
        exported: Dict[str, Path] = {}

        for fmt in formats:
            if fmt not in self.SUPPORTED_FORMATS:
                raise ValueError(
                    f"Unsupported export format: '{fmt}'. "
                    f"Supported formats: {sorted(self.SUPPORTED_FORMATS)}"
                )

            path = destination / f"{base_filename}.{fmt}"

            if fmt == "csv":
                df.to_csv(path, index=False, encoding="utf-8")
            elif fmt == "parquet":
                df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")

            if verify:
                self._verify(path, expected_rows, expected_cols)

            exported[fmt] = path

        return exported

    def export_all(
        self,
        customers_df: pd.DataFrame,
        loans_df: pd.DataFrame,
        analytics_df: Optional[pd.DataFrame] = None,
        formats: Optional[List[str]] = None,
        target_dir: Optional[Path] = None,
    ) -> Dict[str, Dict[str, Path]]:
        """Export raw and processed datasets into their respective folders."""
        raw_dest = Path(target_dir) if target_dir else self.raw_dir
        proc_dest = Path(target_dir) if target_dir else self.processed_dir

        results = {
            "customers": self.export_dataset(customers_df, "customers", formats=formats, target_dir=raw_dest),
            "loans":     self.export_dataset(loans_df,     "loans",     formats=formats, target_dir=raw_dest),
        }
        if analytics_df is not None and not analytics_df.empty:
            results["credit_risk_portfolio"] = self.export_dataset(
                analytics_df, "credit_risk_portfolio", formats=formats, target_dir=proc_dest
            )
        return results

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _verify(path: Path, expected_rows: int, expected_cols: int) -> None:
        """Read *path* back and assert row/column counts match expectations."""
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(f"Export verification failed: file missing or empty at {path}")

        read_df = (
            pd.read_csv(path)
            if path.suffix == ".csv"
            else pd.read_parquet(path, engine="pyarrow")
        )
        actual_rows, actual_cols = read_df.shape
        if actual_rows != expected_rows or actual_cols != expected_cols:
            raise ValueError(
                f"Roundtrip mismatch for {path.name}: "
                f"expected ({expected_rows}, {expected_cols}), got ({actual_rows}, {actual_cols})."
            )


def export_project_datasets(
    customers_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    analytics_df: Optional[pd.DataFrame] = None,
    formats: Optional[List[str]] = None,
    target_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Path]]:
    """Module-level convenience wrapper for :meth:`DataExporter.export_all`."""
    return DataExporter(default_output_dir=target_dir).export_all(
        customers_df, loans_df, analytics_df, formats=formats, target_dir=target_dir
    )