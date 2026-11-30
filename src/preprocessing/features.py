"""Customer-level and time-series aggregates built from cleaned transactions.

These are the tables the churn, segmentation and forecasting modules consume.
No labels are created here: the churn target is a modelling decision and is
defined separately, from these features.
"""

from __future__ import annotations

import pandas as pd


def build_customer_features(
    transactions: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build one row per identified customer with RFM and supporting features.

    ``recency_days`` is measured from ``reference_date``, which defaults to the
    last timestamp in the data. Change the reference date to compute snapshots
    at a different point in time.
    """
    if reference_date is None:
        reference_date = transactions["invoice_datetime"].max()
    reference_date = pd.Timestamp(reference_date)

    identified = transactions.dropna(subset=["customer_id"])
    grouped = identified.groupby("customer_id", observed=True)

    features = pd.DataFrame(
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

    features["recency_days"] = (reference_date - features["last_purchase"]).dt.days
    features["tenure_days"] = (features["last_purchase"] - features["first_purchase"]).dt.days
    features["avg_order_value"] = (features["monetary"] / features["frequency"]).round(2)
    features["avg_days_between_orders"] = (
        features["tenure_days"] / (features["frequency"] - 1)
    ).where(features["frequency"] > 1).round(1)

    features.index.name = "customer_id"
    return features.sort_index().reset_index()


def _sales_lines(transactions: pd.DataFrame, include_service_lines: bool) -> pd.DataFrame:
    """Select the lines that count as merchandise sales."""
    if include_service_lines:
        return transactions
    return transactions[~transactions["is_service_line"]]


def build_daily_sales(
    transactions: pd.DataFrame,
    include_service_lines: bool = False,
) -> pd.DataFrame:
    """Aggregate sales per calendar day, including days with no transactions.

    Every date between the first and last transaction is present; days with no
    sales appear as zeros (the retailer is closed on those days), so the series
    is regular and ready for time-based modelling.
    """
    sales = _sales_lines(transactions, include_service_lines)
    dates = sales["invoice_datetime"].dt.normalize()

    daily = (
        sales.assign(date=dates)
        .groupby("date", observed=True)
        .agg(
            n_invoices=("invoice", "nunique"),
            n_customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
        )
    )

    full_calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_calendar, fill_value=0)
    daily.index.name = "date"
    daily["revenue"] = daily["revenue"].round(2)
    daily["is_trading_day"] = daily["n_invoices"] > 0

    return daily.reset_index()


def build_monthly_sales(
    transactions: pd.DataFrame,
    include_service_lines: bool = False,
) -> pd.DataFrame:
    """Aggregate sales per calendar month."""
    sales = _sales_lines(transactions, include_service_lines)
    months = sales["invoice_datetime"].dt.to_period("M")

    monthly = (
        sales.assign(month=months)
        .groupby("month", observed=True)
        .agg(
            n_invoices=("invoice", "nunique"),
            n_customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            revenue=("revenue", "sum"),
        )
        .reset_index()
    )
    monthly["month"] = monthly["month"].astype(str)
    monthly["revenue"] = monthly["revenue"].round(2)
    return monthly
