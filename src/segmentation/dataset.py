"""Customer-level RFM data for segmentation.

``customer_rfm.csv`` is produced by the preprocessing phase and already holds
one row per identified customer. Segmentation only needs three columns, but the
supporting columns are kept for profiling the clusters afterwards.
"""

from __future__ import annotations

import pandas as pd

from src.data.loader import load_processed_dataset
from src.segmentation.config import (
    FREQUENCY_HIGH_QUANTILE,
    ID_COLUMN,
    MONETARY_HIGH_QUANTILE,
    RECENCY_ACTIVE_QUANTILE,
    RECENCY_COLD_QUANTILE,
    RFM_FEATURES,
)

SUPPORTING_COLUMNS = [
    "country",
    "tenure_days",
    "avg_order_value",
    "n_distinct_products",
    "total_units",
]


def load_customer_rfm() -> pd.DataFrame:
    """Load the customer table and validate that the RFM columns exist."""
    frame = load_processed_dataset("customer_rfm.csv")

    missing = [column for column in [ID_COLUMN, *RFM_FEATURES] if column not in frame.columns]
    if missing:
        raise KeyError(
            f"customer_rfm.csv is missing {missing}. "
            "Run `python -m src.preprocessing.prepare_data` first."
        )

    frame = frame.dropna(subset=RFM_FEATURES).copy()
    frame[ID_COLUMN] = frame[ID_COLUMN].astype("int64")

    # A zero or negative frequency would make log1p meaningless; the cleaning
    # phase cannot produce it, but the guard keeps the contract explicit.
    invalid = (frame["frequency"] < 1) | (frame["monetary"] <= 0) | (frame["recency_days"] < 0)
    if invalid.any():
        raise ValueError(f"{int(invalid.sum())} customers have invalid RFM values")

    return frame.reset_index(drop=True)


def build_rfm_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only the three clustering inputs, in a stable order."""
    return frame[RFM_FEATURES].astype("float64").copy()


def reference_quantiles(frame: pd.DataFrame) -> dict[str, float]:
    """Customer-base percentiles used to interpret clusters in business terms."""
    return {
        "recency_active": float(frame["recency_days"].quantile(RECENCY_ACTIVE_QUANTILE)),
        "recency_cold": float(frame["recency_days"].quantile(RECENCY_COLD_QUANTILE)),
        "frequency_median": float(frame["frequency"].median()),
        "frequency_high": float(frame["frequency"].quantile(FREQUENCY_HIGH_QUANTILE)),
        "monetary_median": float(frame["monetary"].median()),
        "monetary_high": float(frame["monetary"].quantile(MONETARY_HIGH_QUANTILE)),
    }
