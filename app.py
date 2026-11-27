"""
app.py
======
LoanCraft - Application Entry Point

Streamlit interactive dashboard is a planned future enhancement.
For now, the full CLI pipeline is available via main.py.

Usage
-----
Run the data generation pipeline:
    python main.py --customers 20000 --seed 42

Run all tests:
    python -m pytest tests/ -v
"""

if __name__ == "__main__":
    print("=" * 60)
    print("  LoanCraft – Synthetic Loan Data Generator")
    print("=" * 60)
    print()
    print("To run the full pipeline:")
    print("  python main.py --customers 20000 --seed 42")
    print()
    print("To run all tests:")
    print("  python -m pytest tests/ -v")
    print()
    print("Streamlit dashboard: planned future enhancement.")
    print("=" * 60)
