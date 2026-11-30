"""
Generate the sample dataset: data/sample/customer_churn.csv

A synthetic telecom "customer churn" dataset (1,000 rows) with numeric and
categorical columns and a few missing values, so every feature of the app
(missing-value analysis, preprocessing, training) can be demonstrated.

Run:  python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT_FILE = Path(__file__).resolve().parents[1] / "data" / "sample" / "customer_churn.csv"


def make_churn_data(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 75, n_rows)
    tenure = rng.integers(1, 72, n_rows)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber optic", "DSL", "No"], n_rows, p=[0.45, 0.40, 0.15])
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n_rows
    )
    monthly = np.round(rng.normal(65, 25, n_rows).clip(18, 120), 2)
    total = np.round(monthly * tenure * rng.uniform(0.9, 1.1, n_rows), 2)
    support_calls = rng.poisson(1.5, n_rows)
    paperless = rng.choice(["Yes", "No"], n_rows, p=[0.6, 0.4])

    # Churn probability: short tenure, monthly contracts, many support
    # calls and high bills make a customer more likely to leave.
    score = (
        -1.2
        - 0.04 * tenure
        + 1.4 * (contract == "Month-to-month")
        - 0.8 * (contract == "Two year")
        + 0.45 * support_calls
        + 0.015 * (monthly - 65)
        + 0.5 * (internet == "Fiber optic")
        + 0.4 * (payment == "Electronic check")
        + rng.normal(0, 0.6, n_rows)
    )
    churn = (1 / (1 + np.exp(-score)) > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{1000 + i}" for i in range(n_rows)],
            "age": age,
            "tenure_months": tenure,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "paperless_billing": paperless,
            "monthly_charges": monthly,
            "total_charges": total,
            "support_calls": support_calls,
            "churn": churn,
        }
    )

    # Inject ~3% missing values into a few columns (realistic dirty data)
    for col in ["age", "monthly_charges", "total_charges", "internet_service"]:
        idx = rng.choice(n_rows, size=int(0.03 * n_rows), replace=False)
        df.loc[idx, col] = np.nan
    return df


if __name__ == "__main__":
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = make_churn_data()
    data.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(data)} rows to {OUT_FILE}")
    print(data["churn"].value_counts().rename("churn counts"))
