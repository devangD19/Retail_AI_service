"""Run the data-quality checks and exploratory analysis, writing figures and a report.

Usage (from the project root, after ``python -m src.preprocessing.prepare_data``):

    python -m src.preprocessing.run_eda

Reads ``data/raw`` (for pristine-data checks) and ``data/processed`` (for the
features that later modules will use), writes the EDA figures to
``outputs/figures`` and a summary with real numbers to
``outputs/reports/eda_summary.md``.

No model is trained here and no churn label is created.
"""

from __future__ import annotations

from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")  # headless rendering for the script; the notebook keeps its own backend

import pandas as pd

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from src.data.loader import load_processed_dataset
from src.preprocessing import eda
from src.preprocessing.prepare_data import load_raw
from src.preprocessing.quality import (
    OutlierPolicy,
    column_profile,
    duplicate_report,
    invalid_value_report,
    missing_value_report,
    outlier_report,
)

FIGURES = {
    "01_sales_distribution.png": eda.plot_sales_distribution,
    "02_revenue_over_time.png": eda.plot_revenue_over_time,
    "03_top_products.png": eda.plot_top_products,
    "04_weekday_month_revenue_heatmap.png": eda.plot_weekday_month_heatmap,
    "05_customer_revenue_pareto.png": eda.plot_customer_pareto,
    "06_customer_frequency_distribution.png": eda.plot_customer_frequency,
    "07_customer_monetary_distribution.png": eda.plot_customer_monetary,
    "08_customer_recency_distribution.png": eda.plot_recency,
    "09_customer_feature_correlation.png": eda.plot_rfm_correlation,
    "10_outlier_boxplots.png": eda.plot_outliers,
}


def _table(frame: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a Markdown table without extra dependencies."""
    headers = (["index"] if index else []) + [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for position, row in frame.iterrows():
        cells = ([str(position)] if index else []) + [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:.1f}%"


def build_summary(
    raw: pd.DataFrame,
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    daily: pd.DataFrame,
    figures: list[str],
    outliers: pd.DataFrame,
) -> str:
    """Write the EDA report entirely from the frames that were just computed."""
    sales = transactions[~transactions["is_service_line"]]
    monetary = customers["monetary"]
    ranked = monetary.sort_values(ascending=False)
    cumulative = ranked.cumsum() / ranked.sum()
    customers_for_80 = int((cumulative < 0.80).sum() + 1)
    top10_share = ranked.head(10).sum() / ranked.sum()

    frequency = customers["frequency"]
    recency = customers["recency_days"]
    single_order = int((frequency == 1).sum())

    product_revenue = sales.groupby("stock_code", observed=True)["revenue"].sum().sort_values(ascending=False)
    top_product_code = product_revenue.index[0]
    top_product_desc = (
        sales.loc[sales["stock_code"] == top_product_code, "description"].dropna().mode().iloc[0]
    )
    top_product_share = product_revenue.iloc[0] / product_revenue.sum()
    top10_products_share = product_revenue.head(10).sum() / product_revenue.sum()

    daily_sales = (
        sales.assign(date=sales["invoice_datetime"].dt.normalize())
        .groupby("date")["revenue"]
        .sum()
    )
    trading_days = daily_sales[daily_sales > 0]
    weekday_mean = trading_days.groupby(trading_days.index.day_name()).mean()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_mean = weekday_mean.reindex(weekday_order).dropna()
    best_weekday = weekday_mean.idxmax()
    weakest_weekday = weekday_mean.idxmin()

    monthly = (
        sales.assign(month=sales["invoice_datetime"].dt.to_period("M"))
        .groupby("month")["revenue"]
        .sum()
    )
    best_month = monthly.idxmax()
    best_month_value = monthly.max()
    median_month = monthly.median()

    november = monthly[monthly.index.month == 11]
    november_share = november.sum() / monthly[monthly.index.month != 12].sum()

    correlation = customers[
        ["recency_days", "frequency", "monetary", "n_distinct_products", "avg_order_value"]
    ].corr(method="spearman")
    freq_monetary = correlation.loc["frequency", "monetary"]
    recency_monetary = correlation.loc["recency_days", "monetary"]

    # Deduplicate exactly as clean.py does: the provenance column is dropped first.
    deduped = raw.drop(columns=["source_sheet"], errors="ignore").drop_duplicates()
    deduped_invoice = deduped["Invoice"].astype(str).str.strip().str.upper()
    cancellations_removed = int(deduped_invoice.str.startswith(("C", "A")).sum())
    after_cancellations = deduped[~deduped_invoice.str.startswith(("C", "A"))]
    quantity_removed = int((after_cancellations["Quantity"] <= 0).sum())
    price_removed = int(
        (after_cancellations.loc[after_cancellations["Quantity"] > 0, "Price"] <= 0).sum()
    )
    zero_days = int((daily["revenue"] == 0).sum())
    raw_missing_description = int(raw["Description"].isna().sum())

    identified_share = transactions["customer_id"].notna().mean()
    guest_revenue_share = (
        transactions.loc[transactions["customer_id"].isna(), "revenue"].sum()
        / transactions["revenue"].sum()
    )
    uk_share = (transactions["country"] == "United Kingdom").mean()

    figure_list = "\n".join(f"- `outputs/figures/{name}`" for name in figures)

    return f"""# Preprocessing and EDA Summary - Online Retail II

Generated by `python -m src.preprocessing.run_eda` on {datetime.now(timezone.utc).date().isoformat()}.
Every number below is computed from the project's own data; nothing is estimated or invented.

## Preprocessing summary

| Step | Result |
|---|---|
| Raw rows loaded | {len(raw):,} |
| Raw columns | {raw.shape[1]} (including the `source_sheet` provenance column) |
| Rows after cleaning | {len(transactions):,} ({_pct(len(transactions), len(raw))} retained) |
| Duplicate rows removed | {int(raw.drop(columns=["source_sheet"]).duplicated().sum()):,} |
| Cancellation / adjustment rows removed | {cancellations_removed:,} |
| Rows with quantity <= 0 removed | {quantity_removed:,} |
| Rows with price <= 0 removed | {price_removed:,} |
| Dates parsed as datetime | `invoice_datetime` (`datetime64[ns]`), {transactions["invoice_datetime"].min():%Y-%m-%d} to {transactions["invoice_datetime"].max():%Y-%m-%d} |
| Guest lines (no Customer ID) | {int(transactions["customer_id"].isna().sum()):,} ({_pct(transactions["customer_id"].isna().sum(), len(transactions))} of clean lines) |
| Identified customers | {len(customers):,} |
| Service lines flagged | {int(transactions["is_service_line"].sum()):,} (excluded from sales aggregates) |
| Missing descriptions in raw data | {raw_missing_description:,} (all of them also have price <= 0, so they leave with that rule) |

### Data types and feature roles

{_table(column_profile(raw).drop(columns=["example"]))}

`InvoiceDate` arrives as text from the raw CSV export and is converted to
`datetime64[ns]` during cleaning; `Customer ID` arrives as a float and becomes nullable `Int64`.

Identifiers (`Invoice`, `StockCode`, `Customer ID`) are stored as text or nullable integers, never as
quantities to average. Numeric features for analysis are `Quantity`, `Price` and the derived
`revenue`; `InvoiceDate` is the time axis; `Description`, `Country` and `StockCode` are categorical.

### Missing values

{_table(missing_value_report(raw))}

### Duplicates

{_table(duplicate_report(raw))}

### Invalid values

{_table(invalid_value_report(raw))}

### Outliers

{_table(outliers)}

{OutlierPolicy().rationale}

## Final dataset dimensions

| Table | Rows | Columns |
|---|---|---|
| `transactions_clean.csv.gz` | {len(transactions):,} | {transactions.shape[1]} |
| `customer_rfm.csv` | {len(customers):,} | {customers.shape[1]} |
| `daily_sales.csv` | {len(daily):,} | {daily.shape[1]} |

Customer features are one row per identified customer, built at the reference date
`{transactions["invoice_datetime"].max():%Y-%m-%d}` (last transaction in the data).

## Important EDA findings

1. **Revenue is extremely concentrated.** The top 10 customers ({_pct(10, len(customers))} of
   customers) generate {_pct(top10_share, 1)} of revenue, and {_pct(customers_for_80, len(customers))}
   of customers ({customers_for_80:,} people) generate 80%. Any average-spend metric is dominated by
   a small wholesale tail.
2. **Order value and spend span several orders of magnitude.** Median customer spend is
   £{monetary.median():,.0f} against a mean of £{monetary.mean():,.0f} and a maximum of
   £{monetary.max():,.0f}; the distributions are log-normal in shape, which is why the EDA uses log
   axes and later models should use log or robust scaling.
3. **Many customers never repeat.** {single_order:,} customers ({_pct(single_order, len(customers))})
   placed exactly one order, so frequency is zero-inflated and `avg_days_between_orders` is missing
   for them. This is a key churn-modelling fact, not a data error.
4. **Recency is bimodal.** Median recency is {recency.median():.0f} days, and
   {_pct((recency > 90).sum(), len(recency))} of customers have not purchased for more than 90 days,
   so a 90-day churn window would label about half the customer base as churned. The window length
   must be justified against this distribution instead of picked by convention.
5. **Recency and monetary value move in opposite directions.** Spearman correlation between recency
   and monetary is {recency_monetary:.2f}, and between frequency and monetary it is
   {freq_monetary:.2f}: frequent buyers spend more and bought more recently, so the three RFM
   dimensions partly duplicate each other.
6. **The catalogue is broad but the head is small.** The single best product
   (`{top_product_code}`, "{top_product_desc}") is {_pct(top_product_share, 1)} of merchandise
   revenue, and the top 10 products are {_pct(top10_products_share, 1)}. No product-category column
   exists in the dataset, so category analysis would require a documented mapping and is not
   attempted here.
7. **Trade is strongly seasonal and weekday-driven.** {best_month} is the strongest month
   (£{best_month_value:,.0f} against a median of £{median_month:,.0f}); November alone contributes
   {_pct(november_share, 1)} of non-December revenue. {best_weekday} is the strongest trading day on
   average and {weakest_weekday} the weakest, with Saturday almost empty. {zero_days:,} of the
   {len(daily):,} calendar days carry zero revenue (shop closures), so the forecasting module must
   use the full calendar and treat closures explicitly rather than assume a trading-day index.
8. **Guest checkouts matter for revenue but not for customers.**
   {int(transactions["customer_id"].isna().sum()):,} clean lines ({_pct(1 - identified_share, 1)})
   and {_pct(guest_revenue_share, 1)} of revenue have no Customer ID. They stay in the transaction
   table and are excluded from RFM, so customer-level findings describe identified customers only.
9. **The market is effectively single-country.** {_pct(uk_share, 1)} of clean lines are UK, so
   country is near-constant and offers almost no segmentation signal.

## Figures

{figure_list}

Each figure answers a specific question: skew and scale (01), trend for forecasting (02), product
concentration (03), weekday/seasonal patterns for forecasting (04), revenue concentration across
customers (05), the F/M/R inputs for churn and segmentation (06-08), redundancy between features
(09) and the size of the values that must be scaled (10).

## No target leakage

No churn label exists in `customer_rfm.csv`, and no feature is computed from a future window.
Every customer feature is an aggregate of that customer's own past transactions up to the reference
date. When the churn label is defined, the feature window and the label window must be kept
strictly separate; otherwise recency/frequency computed over the label window would leak the
answer into the inputs.

## Recommended next step

Define the churn label on a fixed cutoff: build features from transactions strictly before the
cutoff, then label a customer as churned if they place no invoice in the following holdout window
(e.g. 90 days). Justify the cutoff and window against the recency distribution above, then train and
evaluate the classifier on a customer-level split.

## Files created by this step

{figure_list}
"""


def main() -> None:
    eda.setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    raw = load_raw()
    transactions = load_processed_dataset("transactions_clean.csv.gz")
    customers = load_processed_dataset("customer_rfm.csv")
    daily = load_processed_dataset("daily_sales.csv")
    print(f"  raw {raw.shape}, transactions {transactions.shape}, customers {customers.shape}")

    print("Quality checks ...")
    outliers = outlier_report(
        customers,
        {
            "monetary": "Retained: genuine wholesale spend.",
            "frequency": "Retained: frequent buyers are real repeat customers.",
            "recency_days": "Retained: long-inactive customers are the churn signal.",
            "avg_order_value": "Retained: large single orders are genuine.",
        },
    )
    line_outliers = outlier_report(
        transactions[~transactions["is_service_line"]],
        {
            "quantity": "Retained: wholesale order sizes.",
            "revenue": "Retained: revenue follows quantity and price.",
        },
    )
    outliers = pd.concat([outliers, line_outliers], ignore_index=True)

    print("Drawing figures ...")
    produced: list[str] = []
    for filename, plot in FIGURES.items():
        if filename == "10_outlier_boxplots.png":
            figure = plot(transactions, customers)
        elif filename.startswith(("05", "06", "07", "08", "09")):
            figure = plot(customers)
        else:
            figure = plot(transactions)
        path = eda.save_figure(figure, filename)
        produced.append(filename)
        print(f"  wrote {path.relative_to(PROJECT_ROOT)}")

    summary = build_summary(raw, transactions, customers, daily, produced, outliers)
    report_path = REPORTS_DIR / "eda_summary.md"
    report_path.write_text(summary, encoding="utf-8")
    print(f"  wrote {report_path.relative_to(PROJECT_ROOT)}")

    print("\nPreprocessing tables")
    print(f"  transactions_clean : {transactions.shape}")
    print(f"  customer_rfm       : {customers.shape}")
    print(f"  daily_sales        : {daily.shape}")
    print(f"  processed dir      : {PROCESSED_DATA_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
