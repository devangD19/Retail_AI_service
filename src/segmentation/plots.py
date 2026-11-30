"""Figures for the segmentation module.

Four questions: how k was chosen, where the segments sit in recency/spend space,
what each segment looks like on the three RFM axes, and how customer share
compares with revenue share.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocessing.eda import ACCENT, save_figure, setup_style

SEGMENT_COLORS = {
    "High-Value Loyal Customers": "#1b4965",
    "Regular Customers": "#2a6f97",
    "Occasional Customers": "#6baed6",
    "At-Risk Customers": "#c46a2f",
    "Lost / Dormant Customers": "#9c9c9c",
}


def _color_for(segment: str) -> str:
    for key, color in SEGMENT_COLORS.items():
        if segment.startswith(key):
            return color
    return "#8b1a1a"


def plot_k_selection(table: pd.DataFrame, chosen_k: int, elbow_k: int) -> plt.Figure:
    """Inertia with the elbow, and silhouette per k with the chosen one marked."""
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    axes[0].plot(table["k"], table["inertia"], marker="o", color=ACCENT, linewidth=2)
    axes[0].axvline(elbow_k, color="#8b1a1a", linestyle="--", linewidth=1)
    axes[0].annotate(
        f"elbow k={elbow_k}",
        xy=(elbow_k, table["inertia"].max() * 0.55),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=9,
        color="#8b1a1a",
    )
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Within-cluster sum of squares (inertia)")
    axes[0].set_title("Elbow method")
    axes[0].set_xticks(table["k"])

    axes[1].plot(table["k"], table["silhouette"], marker="o", color="#3d8b8b", linewidth=2)
    chosen_row = table[table["k"] == chosen_k].iloc[0]
    axes[1].scatter([chosen_k], [chosen_row["silhouette"]], s=150, color="#8b1a1a", zorder=5)
    axes[1].annotate(
        f"chosen k={chosen_k}\n(silhouette {chosen_row['silhouette']:.3f})",
        xy=(chosen_k, chosen_row["silhouette"]),
        xytext=(14, 26),
        textcoords="offset points",
        fontsize=9,
        color="#8b1a1a",
        arrowprops={"arrowstyle": "->", "color": "#8b1a1a", "linewidth": 1},
    )
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette score")
    axes[1].set_title("Silhouette score (higher is better separated)")
    axes[1].set_xticks(table["k"])

    figure.suptitle("Choosing k: the elbow sets the region, silhouette decides inside it", y=1.02)
    figure.tight_layout()
    return figure


def plot_segment_scatter(data: pd.DataFrame, profiles: pd.DataFrame) -> plt.Figure:
    """Customers in recency/spend space, with cluster centres in original units."""
    figure, axis = plt.subplots(figsize=(9.6, 5.8))

    for segment, group in data.groupby("segment", observed=True):
        axis.scatter(
            group["recency_days"],
            group["monetary"],
            s=14,
            alpha=0.55,
            color=_color_for(segment),
            label=f"{segment} (n={len(group):,})",
            linewidths=0,
        )

    axis.scatter(
        profiles["recency_mean"],
        profiles["monetary_mean"],
        marker="X",
        s=220,
        edgecolor="white",
        linewidth=1.4,
        color=[_color_for(segment) for segment in profiles["segment"]],
        label="Cluster centre (mean)",
        zorder=5,
    )

    axis.set_yscale("log")
    axis.set_xlabel("Recency: days since last purchase")
    axis.set_ylabel("Monetary value, GBP (log scale)")
    axis.set_title("Customer segments in recency and spend space")
    axis.legend(
        fontsize=8,
        loc="upper left",
        markerscale=1.6,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#dddddd",
    )
    return figure


def plot_profile_heatmap(profiles: pd.DataFrame) -> plt.Figure:
    """Standardised cluster means with the raw values printed in each cell."""
    metrics = ["recency_mean", "frequency_mean", "monetary_mean"]
    raw = profiles[metrics].copy()
    raw.columns = ["Recency (days)", "Frequency (orders)", "Monetary (GBP)"]
    zscores = (raw - raw.mean()) / raw.std(ddof=0)

    annotations = np.empty(raw.shape, dtype=object)
    for i, segment in enumerate(raw.index):
        annotations[i, 0] = f"{raw.iloc[i, 0]:,.0f} d\n({zscores.iloc[i, 0]:+.1f})"
        annotations[i, 1] = f"{raw.iloc[i, 1]:,.1f}\n({zscores.iloc[i, 1]:+.1f})"
        annotations[i, 2] = f"£{raw.iloc[i, 2]:,.0f}\n({zscores.iloc[i, 2]:+.1f})"

    labels = list(profiles["segment"]) if "segment" in profiles.columns else [str(c) for c in profiles.index]

    figure, axis = plt.subplots(figsize=(9.8, 4.8))
    sns.heatmap(
        zscores,
        annot=annotations,
        fmt="",
        cmap="vlag",
        center=0,
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Standardised cluster mean (z)"},
        ax=axis,
        annot_kws={"size": 9},
    )
    axis.set_xticklabels(raw.columns, rotation=0)
    axis.set_yticklabels(labels, rotation=0, fontsize=9)
    axis.set_ylabel("")
    axis.set_title("Cluster RFM profile (raw mean and z-score)\nPositive recency z = less recent = worse")
    return figure


def plot_value_mix(profiles: pd.DataFrame) -> plt.Figure:
    """Share of customers against share of revenue for each segment."""
    order = profiles.sort_values("revenue_share", ascending=True)
    positions = np.arange(len(order))

    figure, axis = plt.subplots(figsize=(10.4, 4.8))
    axis.barh(positions - 0.2, order["share"] * 100, height=0.38, label="Share of customers", color="#9ecae1")
    axis.barh(positions + 0.2, order["revenue_share"] * 100, height=0.38, label="Share of revenue", color="#2a6f97")
    axis.set_yticks(positions)
    if "segment" in order.columns:
        axis.set_yticklabels(list(order["segment"]), fontsize=9)
    else:
        axis.set_yticklabels(order.index, fontsize=9)
    axis.set_xlabel("Share of total, %")
    axis.set_title("Customers and revenue are distributed differently across segments")
    axis.legend(frameon=False, loc="lower right")

    for position, (customer_share, revenue_share) in enumerate(zip(order["share"], order["revenue_share"])):
        axis.annotate(f"{customer_share:.0%}", xy=(customer_share * 100, position - 0.2), xytext=(3, 0),
                      textcoords="offset points", va="center", fontsize=8)
        axis.annotate(f"{revenue_share:.0%}", xy=(revenue_share * 100, position + 0.2), xytext=(3, 0),
                      textcoords="offset points", va="center", fontsize=8)
    return figure


__all__ = [
    "plot_k_selection",
    "plot_profile_heatmap",
    "plot_segment_scatter",
    "plot_value_mix",
    "save_figure",
    "setup_style",
]
