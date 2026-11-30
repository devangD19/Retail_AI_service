"""Cluster profiling and business interpretation.

Names are produced by ordered rules evaluated against each cluster's measured
RFM averages and the customer-base percentiles - never by cluster id, and never
by hand. Every name carries the numbers that justified it, so a reader can
check the interpretation instead of trusting a label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.segmentation.config import ID_COLUMN


def cluster_profiles(frame: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """RFM means, medians and supporting statistics for every cluster."""
    data = frame.copy()
    data["cluster"] = labels

    grouped = data.groupby("cluster", observed=True)
    profiles = pd.DataFrame(
        {
            "customers": grouped[ID_COLUMN].count(),
            "recency_mean": grouped["recency_days"].mean(),
            "recency_median": grouped["recency_days"].median(),
            "frequency_mean": grouped["frequency"].mean(),
            "frequency_median": grouped["frequency"].median(),
            "monetary_mean": grouped["monetary"].mean(),
            "monetary_median": grouped["monetary"].median(),
            "avg_order_value_mean": grouped["avg_order_value"].mean(),
            "tenure_days_median": grouped["tenure_days"].median(),
            "distinct_products_mean": grouped["n_distinct_products"].mean(),
            "revenue": grouped["monetary"].sum(),
        }
    )

    profiles["share"] = profiles["customers"] / profiles["customers"].sum()
    profiles["revenue_share"] = profiles["revenue"] / profiles["revenue"].sum()
    profiles["share_active_90d"] = grouped.apply(
        lambda part: float((part["recency_days"] <= 90).mean()), include_groups=False
    )
    profiles["share_single_order"] = grouped.apply(
        lambda part: float((part["frequency"] == 1).mean()), include_groups=False
    )

    # How mixed a segment is at the edges: share of members beyond the customer
    # base's 75th recency percentile. A loyal group should be near zero here.
    cold_threshold = frame["recency_days"].quantile(0.75)
    profiles["share_inactive_75"] = grouped.apply(
        lambda part: float((part["recency_days"] > cold_threshold).mean()), include_groups=False
    )

    return profiles.round(2).sort_index()


def name_clusters(profiles: pd.DataFrame, reference: dict[str, float]) -> pd.DataFrame:
    """Assign one business name per cluster using its measured RFM averages."""
    rows = []
    for cluster, row in profiles.iterrows():
        recency = float(row["recency_mean"])
        frequency = float(row["frequency_mean"])
        monetary = float(row["monetary_mean"])

        if (
            recency <= reference["recency_active"]
            and frequency >= reference["frequency_high"]
            and monetary >= reference["monetary_high"]
        ):
            name = "High-Value Loyal Customers"
            rationale = (
                f"recent (mean {recency:.0f} days since last order), frequent "
                f"(mean {frequency:.1f} orders, top decile) and high spend "
                f"(mean £{monetary:,.0f}, above the 75th percentile)"
            )
        elif recency > reference["recency_cold"] and (
            frequency >= reference["frequency_median"] or monetary >= reference["monetary_median"]
        ):
            name = "At-Risk Customers"
            rationale = (
                f"inactive for {recency:.0f} days on average, but historically above-median "
                f"activity (mean {frequency:.1f} orders, mean £{monetary:,.0f})"
            )
        elif recency > reference["recency_cold"]:
            name = "Lost / Dormant Customers"
            rationale = (
                f"inactive for {recency:.0f} days on average with below-median frequency "
                f"({frequency:.1f}) and spend (£{monetary:,.0f})"
            )
        elif frequency >= reference["frequency_median"] and monetary >= reference["monetary_median"]:
            name = "Regular Customers"
            rationale = (
                f"recent (mean {recency:.0f} days) with above-median frequency "
                f"({frequency:.1f} orders) and spend (£{monetary:,.0f})"
            )
        else:
            name = "Occasional Customers"
            rationale = (
                f"recent (mean {recency:.0f} days) but below-median frequency "
                f"({frequency:.1f} order(s)) and spend (£{monetary:,.0f})"
            )

        rows.append({"cluster": int(cluster), "segment": name, "rationale": rationale})

    named = pd.DataFrame(rows).set_index("cluster")

    # Two clusters could satisfy the same rule (e.g. two "Occasional" groups at
    # a larger k). Disambiguate deterministically by customer count rather than
    # leaving duplicate names.
    duplicated = named["segment"].duplicated(keep=False)
    if duplicated.any():
        for name, group in named[duplicated].groupby("segment", observed=True):
            ordered = profiles.loc[group.index, "customers"].sort_values(ascending=False).index
            for position, cluster in enumerate(ordered, start=1):
                named.loc[cluster, "segment"] = f"{name} ({position})"

    return named


def attach_segments(frame: pd.DataFrame, labels: np.ndarray, named: pd.DataFrame) -> pd.DataFrame:
    """Return the customer table with ``cluster`` and ``segment`` columns."""
    data = frame.copy()
    data["cluster"] = labels
    data["segment"] = data["cluster"].map(named["segment"])
    return data


def segment_summary(profiles: pd.DataFrame, named: pd.DataFrame) -> pd.DataFrame:
    """Profiles joined with names and rationale, ordered by spend."""
    merged = profiles.join(named)
    return merged.sort_values("monetary_mean", ascending=False)
