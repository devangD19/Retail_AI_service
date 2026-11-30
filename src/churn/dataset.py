"""Build the churn modelling table from cleaned transactions.

The dataset ships no churn label, so the label is derived from behaviour:

    feature window: first transaction ... CHURN_CUTOFF
    label window:   CHURN_CUTOFF + 1 second ... CHURN_CUTOFF + 90 days

A customer with at least ``MIN_ORDERS`` invoices in the feature window is
labelled **churned (1)** when they place no invoice in the label window, and
**retained (0)** otherwise. Features are read only from the feature window, so
the label cannot leak into them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.churn.config import (
    CATEGORICAL_FEATURES,
    CHURN_CUTOFF,
    FEATURE_COLUMNS,
    LABEL_WINDOW_DAYS,
    MIN_ORDERS,
    NUMERIC_FEATURES,
    TARGET,
)
from src.data.loader import load_processed_dataset


@dataclass(frozen=True)
class ChurnDefinition:
    """The rules that turn purchase history into a binary churn label."""

    cutoff: pd.Timestamp = CHURN_CUTOFF
    label_window_days: int = LABEL_WINDOW_DAYS
    min_orders: int = MIN_ORDERS

    @property
    def label_window_end(self) -> pd.Timestamp:
        return self.cutoff + pd.Timedelta(days=self.label_window_days)

    def as_dict(self) -> dict[str, str | int]:
        return {
            "cutoff": self.cutoff.isoformat(),
            "label_window_days": self.label_window_days,
            "label_window_end": self.label_window_end.isoformat(),
            "min_orders": self.min_orders,
        }


@dataclass
class ChurnDataset:
    """Model frame plus the metadata needed to describe and reproduce it."""

    frame: pd.DataFrame
    definition: ChurnDefinition
    summary: dict[str, object] = field(default_factory=dict)

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[FEATURE_COLUMNS]

    @property
    def y(self) -> pd.Series:
        return self.frame[TARGET]

    @property
    def numeric_features(self) -> list[str]:
        return NUMERIC_FEATURES

    @property
    def categorical_features(self) -> list[str]:
        return CATEGORICAL_FEATURES


def _customer_snapshot(transactions: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Aggregate one row per customer using only transactions up to ``cutoff``."""
    grouped = transactions.groupby("customer_id", observed=True)

    snapshot = pd.DataFrame(
        {
            "country": grouped["country"].first(),
            "first_purchase": grouped["invoice_datetime"].min(),
            "last_purchase": grouped["invoice_datetime"].max(),
            "frequency": grouped["invoice"].nunique(),
            "monetary": grouped["revenue"].sum().round(2),
            "total_units": grouped["quantity"].sum(),
            "n_distinct_products": grouped["stock_code"].nunique(),
        }
    )

    snapshot["recency_days"] = (cutoff - snapshot["last_purchase"]).dt.days
    snapshot["customer_age_days"] = (cutoff - snapshot["first_purchase"]).dt.days
    snapshot["avg_order_value"] = (snapshot["monetary"] / snapshot["frequency"]).round(2)

    span_days = (snapshot["last_purchase"] - snapshot["first_purchase"]).dt.days
    snapshot["avg_days_between_orders"] = (
        span_days / (snapshot["frequency"] - 1)
    ).where(snapshot["frequency"] > 1).round(1)

    # Recent-activity features: momentum just before the cutoff, still purely
    # historical because the window ends at the cutoff.
    recent_start = cutoff - pd.Timedelta(days=90)
    recent = transactions[transactions["invoice_datetime"] > recent_start].groupby(
        "customer_id", observed=True
    )
    snapshot["orders_last_90d"] = recent["invoice"].nunique().reindex(snapshot.index, fill_value=0)
    snapshot["monetary_last_90d"] = (
        recent["revenue"].sum().reindex(snapshot.index, fill_value=0).round(2)
    )

    snapshot.index.name = "customer_id"
    return snapshot.reset_index()


def build_churn_dataset(
    transactions: pd.DataFrame,
    definition: ChurnDefinition | None = None,
) -> ChurnDataset:
    """Create the labelled churn table and the summary used in the report."""
    definition = definition or ChurnDefinition()
    cutoff = definition.cutoff
    window_end = definition.label_window_end

    identified = transactions.dropna(subset=["customer_id"]).copy()
    identified["customer_id"] = identified["customer_id"].astype("int64")
    identified = identified[identified["invoice_datetime"] <= window_end]

    pre = identified[identified["invoice_datetime"] <= cutoff]
    post = identified[(identified["invoice_datetime"] > cutoff) & (identified["invoice_datetime"] <= window_end)]

    # Guard rails: the "future" window must really be in the future.
    assert pre["invoice_datetime"].max() <= cutoff, "feature window contains post-cutoff rows"
    assert post["invoice_datetime"].min() > cutoff, "label window overlaps the feature window"

    snapshot = _customer_snapshot(pre, cutoff)
    snapshot = snapshot[snapshot["frequency"] >= definition.min_orders].reset_index(drop=True)
    snapshot = snapshot[snapshot["recency_days"].notna()].reset_index(drop=True)

    buyers = pd.Index(post["customer_id"].unique())
    snapshot[TARGET] = (~snapshot["customer_id"].isin(buyers)).astype(int)

    missing = [column for column in FEATURE_COLUMNS if column not in snapshot.columns]
    if missing:
        raise KeyError(f"Feature columns missing from the snapshot: {missing}")

    n_customers = len(snapshot)
    n_churned = int(snapshot[TARGET].sum())
    summary = {
        "n_customers": n_customers,
        "n_churned": n_churned,
        "n_retained": n_customers - n_churned,
        "churn_rate": n_churned / n_customers if n_customers else float("nan"),
        "feature_window_start": pre["invoice_datetime"].min().isoformat(),
        "feature_window_end": cutoff.isoformat(),
        "label_window_start": cutoff.isoformat(),
        "label_window_end": window_end.isoformat(),
        "n_features": len(FEATURE_COLUMNS),
        "definition": definition.as_dict(),
    }

    return ChurnDataset(
        frame=snapshot[["customer_id", *FEATURE_COLUMNS, TARGET]],
        definition=definition,
        summary=summary,
    )


def load_churn_dataset(definition: ChurnDefinition | None = None) -> ChurnDataset:
    """Load the cleaned transactions and build the churn table."""
    transactions = load_processed_dataset("transactions_clean.csv.gz")
    transactions["invoice_datetime"] = pd.to_datetime(transactions["invoice_datetime"])
    return build_churn_dataset(transactions, definition)


def churn_rate_by_recency(frame: pd.DataFrame) -> pd.DataFrame:
    """Churn rate per recency bucket, used to sanity-check the label."""
    bins = [-1, 30, 60, 90, 180, 365, float("inf")]
    labels = ["0-30", "31-60", "61-90", "91-180", "181-365", "365+"]
    buckets = pd.cut(frame["recency_days"], bins=bins, labels=labels)
    grouped = frame.groupby(buckets, observed=True)[TARGET].agg(["size", "mean"])
    grouped.index.name = "recency_days"
    return grouped.rename(columns={"size": "customers", "mean": "churn_rate"}).reset_index()
