"""Exploratory plots for the retail analytics modules.

Each function draws one figure and returns it; saving is done by
``save_figure`` so the notebook can display the same figures inline that the
script writes to ``outputs/figures``. Figures are chosen for a decision they
support (data quality, churn features, segmentation inputs, forecasting), not
for volume.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

PALETTE = "crest"
ACCENT = "#2a6f97"


def setup_style() -> None:
    """Apply one consistent visual style to every figure."""
    sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(figure: plt.Figure, filename: str, directory: Path = FIGURES_DIR) -> Path:
    """Write a figure to ``outputs/figures`` and return its path.

    The figure is closed afterwards; in a notebook, call the plotting function
    without saving so the figure renders inline.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _merchandise(transactions: pd.DataFrame) -> pd.DataFrame:
    """Sale lines that count as merchandise revenue."""
    return transactions[~transactions["is_service_line"]]


# ---------------------------------------------------------------------------
# Sales
# ---------------------------------------------------------------------------
def plot_sales_distribution(transactions: pd.DataFrame) -> plt.Figure:
    """Line-level and day-level revenue: both are strongly right-skewed."""
    sales = _merchandise(transactions)
    line_revenue = sales.loc[sales["revenue"] > 0, "revenue"]
    daily = sales.assign(date=sales["invoice_datetime"].dt.normalize()).groupby("date")["revenue"].sum()

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.logspace(np.log10(line_revenue.min()), np.log10(line_revenue.max()), 60)
    axes[0].hist(line_revenue, bins=bins, color=ACCENT, edgecolor="white", linewidth=0.3)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Revenue per invoice line, GBP (log scale)")
    axes[0].set_ylabel("Number of lines")
    axes[0].set_title("Sales distribution: invoice lines")
    axes[0].axvline(line_revenue.median(), color="black", linestyle="--", linewidth=1)
    axes[0].annotate(
        f"median £{line_revenue.median():.2f}",
        xy=(line_revenue.median(), axes[0].get_ylim()[1] * 0.85),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8,
    )

    axes[1].hist(daily / 1000, bins=50, color="#3d8b8b", edgecolor="white", linewidth=0.4)
    axes[1].set_xlabel("Merchandise revenue per trading day, £ thousands")
    axes[1].set_ylabel("Number of days")
    axes[1].set_title("Sales distribution: calendar days")
    axes[1].axvline(daily.median() / 1000, color="black", linestyle="--", linewidth=1)
    axes[1].annotate(
        f"median £{daily.median() / 1000:.1f}k",
        xy=(daily.median() / 1000, axes[1].get_ylim()[1] * 0.85),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8,
    )
    figure.suptitle("Both sales levels are right-skewed, so log/robust scaling is needed", y=1.02)
    return figure


def plot_revenue_over_time(transactions: pd.DataFrame) -> plt.Figure:
    """Daily revenue with a 7-day rolling mean, plus monthly totals."""
    sales = _merchandise(transactions)
    daily = (
        sales.assign(date=sales["invoice_datetime"].dt.normalize())
        .groupby("date")
        .agg(revenue=("revenue", "sum"))
    )
    monthly = sales.assign(month=sales["invoice_datetime"].dt.to_period("M")).groupby("month")["revenue"].sum()

    figure, axes = plt.subplots(2, 1, figsize=(13, 7), gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(daily.index, daily["revenue"] / 1000, color="#9ecae1", linewidth=0.9, label="Daily revenue")
    axes[0].plot(
        daily.index,
        daily["revenue"].rolling(7, min_periods=1).mean() / 1000,
        color=ACCENT,
        linewidth=2,
        label="7-day rolling mean",
    )
    axes[0].set_ylabel("£ thousands")
    axes[0].set_title("Daily merchandise revenue")
    axes[0].legend(loc="upper left", frameon=False)
    peaks = daily["revenue"].nlargest(5)
    for date, value in peaks.items():
        axes[0].annotate(
            date.strftime("%d %b %y"),
            xy=(date, value / 1000),
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=7,
            ha="center",
            color="#8b1a1a",
        )

    axes[1].bar(
        [str(period) for period in monthly.index],
        monthly.values / 1000,
        color="#6baed6",
        edgecolor="white",
    )
    axes[1].set_ylabel("£ thousands")
    axes[1].set_title("Monthly merchandise revenue (Dec 2011 ends on the 9th)")
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    figure.tight_layout()
    return figure


def plot_top_products(transactions: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    """The products that drive revenue and the products that drive volume."""
    sales = _merchandise(transactions)
    description = (
        sales.assign(description=sales["description"].fillna(sales["stock_code"]))
        .groupby("stock_code", observed=True)["description"]
        .agg(lambda values: values.mode().iloc[0])
    )
    products = sales.groupby("stock_code", observed=True).agg(
        revenue=("revenue", "sum"), units=("quantity", "sum")
    )
    products["description"] = description.reindex(products.index).str.slice(0, 40)

    by_revenue = products.nlargest(top_n, "revenue")
    by_units = products.nlargest(top_n, "units")
    share = 100 * by_revenue["revenue"].sum() / products["revenue"].sum()

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    sns.barplot(
        data=by_revenue.reset_index(),
        y="description",
        x="revenue",
        ax=axes[0],
        color="#3d8b8b",
    )
    axes[0].set_title(f"Top {top_n} products by revenue ({share:.1f}% of merchandise revenue)")
    axes[0].set_xlabel("Revenue, GBP")
    axes[0].set_ylabel("")

    sns.barplot(
        data=by_units.reset_index(),
        y="description",
        x="units",
        ax=axes[1],
        color="#9ecae1",
    )
    axes[1].set_title(f"Top {top_n} products by units sold")
    axes[1].set_xlabel("Units sold")
    axes[1].set_ylabel("")
    figure.tight_layout()
    return figure


def plot_weekday_month_heatmap(transactions: pd.DataFrame) -> plt.Figure:
    """Average merchandise revenue by month and weekday (forecasting seasonality)."""
    sales = _merchandise(transactions)
    frame = sales.assign(
        month=sales["invoice_datetime"].dt.strftime("%b %Y"),
        month_start=sales["invoice_datetime"].dt.to_period("M").dt.to_timestamp(),
        weekday=sales["invoice_datetime"].dt.day_name(),
    )
    daily = frame.groupby(["month_start", "month", "weekday"])["revenue"].sum().reset_index()
    pivot = daily.pivot_table(index="month", columns="weekday", values="revenue", aggfunc="mean")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot.reindex(columns=order)
    pivot = pivot.loc[
        frame.drop_duplicates("month").sort_values("month_start")["month"].tolist()
    ]

    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        pivot / 1000,
        cmap="crest",
        ax=axis,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mean revenue per active day, £ thousands"},
    )
    axis.set_title("Mean merchandise revenue by month and weekday")
    axis.set_xlabel("")
    axis.set_ylabel("")
    return figure


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
def plot_customer_pareto(customers: pd.DataFrame) -> plt.Figure:
    """Cumulative share of revenue against the share of customers."""
    monetary = customers["monetary"].sort_values(ascending=False).to_numpy()
    cumulative = np.cumsum(monetary) / monetary.sum()
    share_of_customers = np.arange(1, len(monetary) + 1) / len(monetary)
    eighty = int(np.searchsorted(cumulative, 0.80) + 1)

    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    axis.plot(share_of_customers * 100, cumulative * 100, color=ACCENT, linewidth=2)
    axis.fill_between(share_of_customers * 100, cumulative * 100, color="#9ecae1", alpha=0.4)
    axis.axhline(80, color="grey", linestyle="--", linewidth=1)
    axis.axvline(80, color="grey", linestyle=":", linewidth=1)
    axis.annotate(
        f"{eighty:,} customers ({100 * eighty / len(monetary):.0f}%)\nbring 80% of revenue",
        xy=(100 * eighty / len(monetary), 80),
        xytext=(12, -34),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    axis.set_xlabel("Share of identified customers, %")
    axis.set_ylabel("Cumulative share of revenue, %")
    axis.set_title("Revenue concentration across customers")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 101)
    return figure


def plot_customer_frequency(customers: pd.DataFrame) -> plt.Figure:
    """How many orders customers place (the F in RFM)."""
    frequency = customers["frequency"]
    single = int((frequency == 1).sum())

    figure, axis = plt.subplots(figsize=(8, 4.4))
    # Log-spaced bins keep the long tail visible without clipping any customer.
    bins = np.logspace(0, np.log10(frequency.max() + 1), 40)
    axis.hist(frequency, bins=bins, color="#3d8b8b", edgecolor="white", linewidth=0.3)
    axis.set_xscale("log")
    axis.set_xlabel("Number of invoices per customer (log scale)")
    axis.set_ylabel("Number of customers")
    axis.set_title("Customer frequency distribution")
    axis.annotate(
        f"{single:,} customers ({100 * single / len(frequency):.1f}%) ordered exactly once",
        xy=(0.32, 0.9),
        xycoords="axes fraction",
        fontsize=9,
    )
    axis.axvline(frequency.median(), color="black", linestyle="--", linewidth=1)
    axis.annotate(
        f"median {frequency.median():.0f}",
        xy=(frequency.median(), axis.get_ylim()[1] * 0.5),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8,
    )
    return figure


def plot_customer_monetary(customers: pd.DataFrame) -> plt.Figure:
    """Total spend per customer (the M in RFM), on a log scale."""
    monetary = customers.loc[customers["monetary"] > 0, "monetary"]
    bins = np.logspace(np.log10(monetary.min()), np.log10(monetary.max()), 45)

    figure, axis = plt.subplots(figsize=(8, 4.4))
    axis.hist(monetary, bins=bins, color="#6baed6", edgecolor="white", linewidth=0.3)
    axis.set_xscale("log")
    axis.set_xlabel("Total revenue per customer, GBP (log scale)")
    axis.set_ylabel("Number of customers")
    axis.set_title("Customer monetary value distribution")
    axis.axvline(monetary.median(), color="black", linestyle="--", linewidth=1, label="median")
    axis.axvline(monetary.mean(), color="#8b1a1a", linestyle=":", linewidth=1, label="mean")
    axis.legend(frameon=False, fontsize=8)
    axis.annotate(
        f"median £{monetary.median():,.0f}   mean £{monetary.mean():,.0f}",
        xy=(0.02, 0.9),
        xycoords="axes fraction",
        fontsize=9,
    )
    return figure


def plot_recency(customers: pd.DataFrame) -> plt.Figure:
    """Days since each customer's last purchase (the R in RFM)."""
    recency = customers["recency_days"].dropna()

    figure, axis = plt.subplots(figsize=(8, 4.4))
    axis.hist(recency, bins=30, color="#9ecae1", edgecolor="white", linewidth=0.4)
    axis.set_xlabel("Days since last purchase (reference date = last transaction)")
    axis.set_ylabel("Number of customers")
    axis.set_title("Customer recency distribution")
    axis.axvline(recency.median(), color="black", linestyle="--", linewidth=1)
    axis.annotate(
        f"median {recency.median():.0f} days\n{100 * (recency > 90).mean():.0f}% inactive for over 90 days",
        xy=(recency.median(), axis.get_ylim()[1] * 0.88),
        xytext=(12, 0),
        textcoords="offset points",
        fontsize=9,
    )
    return figure


def plot_rfm_correlation(customers: pd.DataFrame) -> plt.Figure:
    """Spearman correlation of the customer features (no target column involved)."""
    features = [
        "recency_days",
        "frequency",
        "monetary",
        "total_units",
        "n_distinct_products",
        "avg_order_value",
        "tenure_days",
        "avg_days_between_orders",
    ]
    correlation = customers[features].corr(method="spearman")

    figure, axis = plt.subplots(figsize=(8, 6.4))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 8},
        ax=axis,
    )
    axis.set_title("Spearman correlation of customer features")
    return figure


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------
def plot_outliers(transactions: pd.DataFrame, customers: pd.DataFrame) -> plt.Figure:
    """Log-scale boxplots of the columns where outliers were measured."""
    sales = _merchandise(transactions)
    panels = [
        ("Line quantity", sales["quantity"]),
        ("Line revenue, GBP", sales.loc[sales["revenue"] > 0, "revenue"]),
        ("Customer monetary, GBP", customers.loc[customers["monetary"] > 0, "monetary"]),
        ("Customer frequency", customers["frequency"]),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    for axis, (label, values) in zip(axes, panels):
        sns.boxplot(y=values, ax=axis, color="#9ecae1", width=0.4, fliersize=1.5,
                    flierprops={"marker": ".", "alpha": 0.4})
        axis.set_yscale("log")
        axis.set_title(label, fontsize=10)
        axis.set_ylabel("")
    figure.suptitle("Outliers are genuine wholesale orders: retained, not clipped", y=1.02)
    figure.tight_layout()
    return figure
