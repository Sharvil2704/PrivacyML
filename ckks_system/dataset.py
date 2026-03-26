"""
Random dataset generator — financial/sensor tabular data.
"""

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "amount", "balance", "credit_score", "transaction_count",
    "risk_score", "latitude", "longitude",
    "avg_daily_spend", "monthly_income", "debt_ratio",
    "login_frequency", "session_duration", "api_calls",
]


def generate_dataset(n_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    data: dict = {
        "record_id":          [f"REC-{i:08d}" for i in range(n_rows)],
        "user_id":            rng.integers(10_000, 99_999, n_rows),
        "amount":             rng.uniform(0.01, 50_000.0, n_rows).round(2),
        "balance":            rng.uniform(0.0, 2_000_000.0, n_rows).round(2),
        "credit_score":       rng.integers(300, 851, n_rows).astype(float),
        "transaction_count":  rng.integers(0, 1000, n_rows).astype(float),
        "risk_score":         rng.uniform(0.0, 1.0, n_rows).round(6),
        "latitude":           rng.uniform(-90.0, 90.0, n_rows).round(6),
        "longitude":          rng.uniform(-180.0, 180.0, n_rows).round(6),
        "avg_daily_spend":    rng.uniform(0.0, 5_000.0, n_rows).round(2),
        "monthly_income":     rng.uniform(1_000.0, 50_000.0, n_rows).round(2),
        "debt_ratio":         rng.uniform(0.0, 2.0, n_rows).round(4),
        "login_frequency":    rng.integers(0, 30, n_rows).astype(float),
        "session_duration":   rng.uniform(0.0, 3600.0, n_rows).round(2),
        "api_calls":          rng.integers(0, 10_000, n_rows).astype(float),
    }

    return pd.DataFrame(data)


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in NUMERIC_COLUMNS if c in df.columns]
