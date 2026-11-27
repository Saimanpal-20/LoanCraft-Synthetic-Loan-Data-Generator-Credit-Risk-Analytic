"""
utils.py
--------
Shared helpers used across LoanCraft modules. Logging, filesystem, and
formatting utilities kept in one place so nothing is duplicated.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a named logger with a consistent timestamp format.

    Usage::

        log = get_logger(__name__)
        log.info("Generated %d records", n)
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_directory(path: Union[str, Path]) -> Path:
    """Create *path* (and any missing parents) and return it as a Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def format_currency(value: float, symbol: str = "$") -> str:
    """Format *value* as a human-readable currency string.

    >>> format_currency(1_234_567.89)
    '$1,234,567.89'
    """
    return f"{symbol}{value:,.2f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a decimal fraction as a percentage string.

    >>> format_percentage(0.1567)
    '15.67%'
    """
    return f"{value * 100:.{decimals}f}%"


def format_large_number(value: float) -> str:
    """Format large numbers with K / M / B suffixes for dashboard readability.

    >>> format_large_number(1_500_000)
    '1.50M'
    """
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}{abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}{abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}{abs_val / 1_000:.2f}K"
    return f"{sign}{abs_val:.2f}"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two numbers, returning *default* when denominator is zero."""
    return default if denominator == 0 else numerator / denominator