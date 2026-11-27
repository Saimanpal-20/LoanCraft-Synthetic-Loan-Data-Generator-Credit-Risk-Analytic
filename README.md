# LoanCraft — Synthetic Loan Data Generator & Credit Risk Analytics

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-41%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Data Formats](https://img.shields.io/badge/Formats-CSV%20%7C%20Parquet-orange.svg)](https://arrow.apache.org/)
[![Code Style](https://img.shields.io/badge/Code%20Style-PEP%208-blue.svg)](https://peps.python.org/pep-0008/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

LoanCraft is a financial data engineering and credit analytics system built in Python. It generates high-fidelity synthetic borrower demographics, amortized credit facilities, and calibrated default outcomes based on empirical retail credit risk mechanics.

Real credit bureau and retail banking datasets are strictly proprietary under GDPR, CCPA, and FCRA regulations. LoanCraft generates mathematically coherent, privacy-safe synthetic datasets that preserve the multi-variable correlations required for credit risk modelling, stress testing, and data engineering pipelines.

---

## Highlights

- **Realistic Income Modeling:** Right-skewed log-normal distributions adjusted for education level, career experience, and employment status.
- **Financial Annuity Math:** Vectorized Equated Monthly Installment (EMI) calculations using textbook banking formulas with zero-division edge-case handling.
- **Probabilistic Risk Engine:** Generates FICO-scale credit scores (300–850), Debt-to-Income (DTI) ratios, credit utilization, and default probabilities through a calibrated logistic model producing realistic 7–9% portfolio default rates.
- **Automated Data Quality Audit:** 15 deterministic validation checks covering referential integrity, range boundaries, and formula consistency with JSON reporting.
- **Production Data Layout:** Structured into `data/raw/` (source entities) and `data/processed/` (analytical risk-enriched portfolio) with Snappy-compressed Apache Parquet and CSV dual exports.
- **Exploratory Visualizations:** 12 statistical figures covering demographic distributions, risk tiers, and multi-variable correlation heatmaps.
- **Test-Driven Design:** 41 comprehensive Pytest unit tests verifying business rules, mathematical correctness, and reproducibility across random seeds.

---

## Project Structure

```text
loan-craft/
├── config/
│   ├── __init__.py
│   └── settings.py          # Centralized risk boundaries, parameters & directory paths
├── data/
│   ├── raw/                 # Raw generated entities
│   │   ├── customers.csv & customers.parquet
│   │   └── loans.csv & loans.parquet
│   └── processed/           # Feature-engineered & risk-evaluated portfolio
│       └── credit_risk_portfolio.csv & credit_risk_portfolio.parquet
├── output/
│   ├── charts/              # 12 publication-ready analytical PNG figures
│   └── reports/             # JSON data quality audit reports & schema.sql
├── src/
│   ├── __init__.py
│   ├── customer_generator.py # Module 1: Demographic & financial profile generation
│   ├── loan_generator.py     # Module 2: Credit facilities & exact EMI annuity calculation
│   ├── credit_risk.py        # Module 3: FICO scores, DTI, & logistic default probability
│   ├── data_validator.py     # Module 4: 15-check automated data quality engine
│   ├── data_exporter.py      # Module 5: CSV & Apache Parquet dual exporter
│   ├── data_analyzer.py      # Module 6: Statistical KPI engine & 12 EDA figures
│   ├── database.py           # Module 7: Optional PostgreSQL DDL & analytical queries
│   └── utils.py              # Shared logging, formatting & filesystem helpers
├── tests/                    # 41 unit tests across 6 test modules
│   ├── test_customers.py
│   ├── test_loans.py
│   ├── test_credit_risk.py
│   ├── test_validation.py
│   ├── test_exporter.py
│   └── test_database.py
├── notebooks/
│   └── exploratory_analysis.ipynb # Interactive Jupyter exploration workflow
├── docs/
│   └── data_dictionary.md   # Complete schema and column documentation
├── main.py                  # End-to-end CLI orchestrator
├── app.py                   # Entry point stub for future interactive UI
├── conftest.py              # Pytest & IDE root discovery configuration
├── pytest.ini               # Test runner configuration
└── requirements.txt         # Core dependencies
```

---

## Financial Mechanics & Formulas

### 1. Equated Monthly Installment (EMI)
Loan facilities compute monthly payment obligations using the standard fixed-rate amortizing annuity formula:

$$\text{EMI} = P \cdot \frac{r(1 + r)^n}{(1 + r)^n - 1}$$

Where:
- $P$ = Principal loan amount
- $r$ = Monthly interest rate ($\text{Annual Rate} / (12 \times 100)$)
- $n$ = Loan term in months

For zero-interest loans ($r = 0$), the formula safely reduces to $\text{EMI} = P / n$.

### 2. Debt-to-Income (DTI) Ratio
Borrower monthly obligations include estimated existing revolving credit payments ($3.5\%$ of outstanding debt) plus the new facility EMI:

$$\text{DTI} = \frac{\text{Monthly Obligations} + \text{New EMI}}{\max(\text{Monthly Gross Income}, 1)}$$

### 3. Calibrated Default Risk Model
Default probability is modeled using a logistic link function calibrated to retail portfolio benchmarks:

$$P(\text{Default}) = \frac{1}{1 + e^{-z}}$$

Where the log-odds logit $z$ is parameterized as:

$$z = \beta_0 + \beta_1 \cdot \text{Score}_{\text{norm}} + \beta_2 \cdot \text{DTI} + \beta_3 \cdot \text{Defaults} + \beta_4 \cdot \text{Util} + \beta_5 \cdot \text{Tenure} + \beta_6 \cdot \text{Secured}$$

In banking operations, default flags are only realized on funded (*Approved*) facilities. Applications rejected during underwriting cannot default.

---

## Quickstart

### Prerequisites
- Python 3.11, 3.12, or 3.15
- Windows, macOS, or Linux

### Setup
```powershell
# 1. Navigate to the project root
cd loan-craft

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # On Linux/macOS: source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline
```powershell
# Generate standard 20,000 customer portfolio with seed 42
python main.py

# Custom record volume and reproducibility seed
python main.py --customers 50000 --seed 123 --formats csv parquet
```

---

## Automated Data Quality Engine

Every run automatically verifies 15 deterministic checks before finalizing exports:

| ID | Check Description | Condition / Target | Status |
|:---|:---|:---|:---:|
| 1 | Customer Completeness | Zero null values in demographics | **PASSED** |
| 2 | Customer ID Uniqueness | 100% unique primary keys (`CUST-XXXXXX`) | **PASSED** |
| 3 | Age Bounds | All borrower ages in $[18, 75]$ | **PASSED** |
| 4 | Income Thresholds | Annual income $\ge \$12,000$ | **PASSED** |
| 5 | Employment Tenure Logic | $\text{Tenure} \le (\text{Age} - 18)$ | **PASSED** |
| 6 | Loan Completeness | Zero null values in loan records | **PASSED** |
| 7 | Loan ID Uniqueness | 100% unique primary keys (`LOAN-XXXXXX`) | **PASSED** |
| 8 | Referential Integrity | All loan `customer_id` keys exist in customers | **PASSED** |
| 9 | Loan Amount Bounds | Principal amounts in $[\$1,000, \$150,000]$ | **PASSED** |
| 10 | Interest Rate Bounds | APR values in $[4.5\%, 28.5\%]$ | **PASSED** |
| 11 | EMI Calculation Accuracy | Discrepancy vs recomputed formula $< \$1.00$ | **PASSED** |
| 12 | Loan Purpose Validity | Values belong to configured catalog | **PASSED** |
| 13 | Credit Score Boundary | FICO scores strictly in $[300, 850]$ | **PASSED** |
| 14 | Default Probability Bounds | Probabilities strictly in $[0.0, 1.0]$ | **PASSED** |
| 15 | Funded Default Integrity | Rejected applications never flagged as defaulted | **PASSED** |

Results are written to `output/reports/quality_report.json`.

---

## Testing

Run the full test suite with Pytest:

```powershell
python -m pytest tests/ -v
```

All 41 unit tests run in ~3 seconds and validate every generation component, mathematical edge case, and exporter verification mechanism.

---

## Running in PyCharm

1. Open PyCharm: **File → Open... → select `loan-craft`**.
2. Set Python Interpreter: **Settings → Project: loan-craft → Python Interpreter → Add Existing** (`loan-craft\venv\Scripts\python.exe`).
3. If not already recognized, right-click the root folder in Project view and select **Mark Directory as → Sources Root**.
4. Open the built-in terminal (`Alt + F12`) and run `python main.py` or `python -m pytest`.

---

## Generated Artifacts

- **Datasets (`data/`):**
  - `data/raw/customers.csv` & `data/raw/customers.parquet`
  - `data/raw/loans.csv` & `data/raw/loans.parquet`
  - `data/processed/credit_risk_portfolio.csv` & `data/processed/credit_risk_portfolio.parquet`
- **Quality Reports (`output/reports/`):**
  - `quality_report.json` — Detailed audit summary
  - `schema.sql` — PostgreSQL DDL schema with primary/foreign keys and indexes
- **Visual Analytics (`output/charts/`):**
  - 12 high-resolution PNG charts covering age, income, FICO tiers, DTI, default probabilities, and correlation matrices.

---

## Author & Maintainer

Developed and maintained by **Saiman** as an end-to-end data engineering and credit analytics system. Designed for production-level maintainability, reproducibility, and high-performance financial data simulation.