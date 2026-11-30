"""Configuration for the churn module.

The dataset has **no churn column**, so churn is defined from observed purchase
behaviour: features are built from everything up to a cutoff date, and a
customer is labelled churned when they place no order in the window that
follows it. Every choice below is recorded in the saved model metadata and in
``outputs/reports/churn_model_report.md`` so the label can be audited.
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Label definition
# ---------------------------------------------------------------------------
# 2011-09-09 is the start of the final full quarter of the data. Ending the
# cutoff at 23:59:59 keeps the whole day in the feature window.
CHURN_CUTOFF: pd.Timestamp = pd.Timestamp("2011-09-09 23:59:59")
"""Last moment included in the feature window."""

LABEL_WINDOW_DAYS: int = 90
"""Length of the holdout window used to observe a repeat purchase.

90 days matches a quarter of trading and the recency distribution seen in the
EDA (about half of customers had not ordered for 90 days at the end of data).
"""

MIN_ORDERS: int = 1
"""Minimum invoices in the feature window for a customer to enter the dataset."""

TARGET: str = "churned"
"""Name of the binary target column (1 = no purchase in the label window)."""

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
# All are computed from transactions on or before CHURN_CUTOFF only.
NUMERIC_FEATURES: list[str] = [
    "recency_days",       # days since last order at the cutoff
    "customer_age_days",  # days since first order at the cutoff
    "frequency",          # distinct invoices in the feature window
    "monetary",           # total revenue in the feature window
    "total_units",        # units bought in the feature window
    "n_distinct_products",
    "avg_order_value",
    "avg_days_between_orders",
    "orders_last_90d",    # invoices in the 90 days before the cutoff
    "monetary_last_90d",  # revenue in the 90 days before the cutoff
]

CATEGORICAL_FEATURES: list[str] = ["country"]

# Columns whose distribution is heavy-tailed (see the EDA figures); they are
# log1p-transformed before scaling so linear models see a usable spread.
SKEWED_FEATURES: list[str] = [
    "monetary",
    "total_units",
    "avg_order_value",
    "monetary_last_90d",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
DECISION_THRESHOLD: float = 0.5

RISK_BANDS: tuple[tuple[float, str], ...] = (
    (0.35, "low"),
    (0.60, "medium"),
    (1.01, "high"),
)
"""Upper probability bound for each risk band, used by the prediction helper."""
