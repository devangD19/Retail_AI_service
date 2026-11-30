"""Prepare the processed datasets from the raw Online Retail II files.

Usage (from the project root, after running ``python -m src.data.ingest``):

    python -m src.preprocessing.prepare_data

Writes to ``data/processed/``:

    transactions_clean.csv.gz   cleaned sale lines (all customers)
    customer_rfm.csv            one row per identified customer
    daily_sales.csv             daily merchandise sales, full calendar
    monthly_sales.csv           monthly merchandise sales
    metadata.json               provenance, row counts and cleaning log

and a Markdown audit to ``outputs/reports/data_audit.md``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, PROJECT_ROOT, RAW_DATA_DIR, REPORTS_DIR
from src.preprocessing.clean import SERVICE_STOCK_CODES, clean_transactions
from src.preprocessing.features import (
    build_customer_features,
    build_daily_sales,
    build_monthly_sales,
)

DATASET_NAME = "Online Retail II"
DATASET_SOURCE = "UCI Machine Learning Repository, dataset 502 (donor: Daqing Chen)"
DATASET_DOI = "10.24432/C5CG6D"
DATASET_LICENSE = "CC BY 4.0"
DATASET_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK_NAME = "online_retail_II.xlsx"
ZIP_NAME = "online_retail_II.zip"

OUTPUT_FILES = {
    "transactions_clean.csv.gz": "Cleaned sale lines: duplicates, cancellations, adjustments and non-positive values removed.",
    "customer_rfm.csv": "One row per identified customer with recency, frequency, monetary and supporting features.",
    "daily_sales.csv": "Merchandise sales per calendar day (service lines excluded), with zero-sales days included.",
    "monthly_sales.csv": "Merchandise sales per calendar month (service lines excluded).",
}


def load_raw() -> pd.DataFrame:
    """Load and concatenate every raw CSV written by ``src.data.ingest``."""
    raw_files = sorted(RAW_DATA_DIR.glob("*.csv.gz"))
    if not raw_files:
        raise FileNotFoundError(
            f"No raw CSV files found in {RAW_DATA_DIR}. "
            "Run `python -m src.data.ingest` after downloading the UCI workbook."
        )
    frames = []
    for path in raw_files:
        frame = pd.read_csv(path)
        frame["source_sheet"] = path.name.replace(".csv.gz", "")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def sha256_of(path: Path) -> str | None:
    """Return the SHA-256 of a file, or None if it is not present."""
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percent(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "n/a"


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_report(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    log: list[dict[str, int | str]],
    outputs: dict[str, pd.DataFrame],
    reference_date: pd.Timestamp,
) -> str:
    """Render the Markdown data audit report from the frames actually used."""
    raw_rows = len(raw)
    sheet_counts = raw.groupby("source_sheet", observed=True).size()

    missing_rows = [
        [column, f"{count:,}", _percent(count, raw_rows)]
        for column, count in raw.isna().sum().items()
        if column != "source_sheet" and count > 0
    ]

    invoice_upper = raw["Invoice"].astype(str).str.strip().str.upper()
    cancellations = int(invoice_upper.str.startswith("C").sum())
    adjustments = int(invoice_upper.str.startswith("A").sum())
    duplicates = int(raw.drop(columns=["source_sheet"]).duplicated().sum())

    duplicates_section = _markdown_table(
        ["Check", "Lines", "Share of raw"],
        [
            ["Exact duplicate lines (the two sheets overlap 1-9 Dec 2010)", f"{duplicates:,}", _percent(duplicates, raw_rows)],
            ["Cancellation lines (invoice starts with C)", f"{cancellations:,}", _percent(cancellations, raw_rows)],
            ["Accounting adjustment lines (invoice starts with A)", f"{adjustments:,}", _percent(adjustments, raw_rows)],
            ["Lines with Quantity <= 0", f"{int((raw['Quantity'] <= 0).sum()):,}", _percent(int((raw['Quantity'] <= 0).sum()), raw_rows)],
            ["Lines with Price <= 0", f"{int((raw['Price'] <= 0).sum()):,}", _percent(int((raw['Price'] <= 0).sum()), raw_rows)],
            ["Lines with a missing Description", f"{int(raw['Description'].isna().sum()):,}", _percent(int(raw['Description'].isna().sum()), raw_rows)],
            ["Lines with a missing Customer ID", f"{int(raw['Customer ID'].isna().sum()):,}", _percent(int(raw['Customer ID'].isna().sum()), raw_rows)],
        ],
    )

    cleaned_dates = clean["invoice_datetime"]
    weekday_counts = cleaned_dates.dt.day_name().value_counts()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday_section = _markdown_table(
        ["Weekday", "Sale lines"],
        [[day, f"{int(weekday_counts.get(day, 0)):,}"] for day in weekday_order],
    )

    log_section = _markdown_table(
        ["Cleaning step", "Before", "After", "Removed"],
        [
            [step["step"], f"{step['rows_before']:,}", f"{step['rows_after']:,}", f"{step['removed']:,}"]
            for step in log
        ],
    )

    output_rows = []
    for filename, description in OUTPUT_FILES.items():
        frame = outputs[filename]
        output_rows.append([f"`{filename}`", f"{len(frame):,}", f"{frame.shape[1]}", description])

    identified = int(clean["customer_id"].nunique())
    guest_lines = int(clean["customer_id"].isna().sum())
    service_lines = int(clean["is_service_line"].sum())
    distinct_dates = int(cleaned_dates.dt.normalize().nunique())
    calendar_days = (cleaned_dates.max().normalize() - cleaned_dates.min().normalize()).days + 1

    return f"""# Data Audit - {DATASET_NAME}

Generated by `python -m src.preprocessing.prepare_data` on {datetime.now(timezone.utc).date().isoformat()}.

## Source

| Item | Value |
|---|---|
| Dataset | {DATASET_NAME} |
| Publisher | {DATASET_SOURCE} |
| DOI | {DATASET_DOI} |
| Licence | {DATASET_LICENSE} |
| Download | {DATASET_URL} |
| Raw workbook | `data/raw/{WORKBOOK_NAME}` |
| Workbook SHA-256 | `{sha256_of(RAW_DATA_DIR / WORKBOOK_NAME) or "not present"}` |
| Transaction period | {cleaned_dates.min():%Y-%m-%d} to {cleaned_dates.max():%Y-%m-%d} |

One row of the source file is one line of one invoice, not one order and not one customer.

## Size

{_markdown_table(["Source sheet", "Rows"], [[name, f"{count:,}"] for name, count in sheet_counts.items()] + [["**Combined**", f"**{raw_rows:,}**"]])}

- Raw rows: **{raw_rows:,}**
- Raw columns: **8** (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`)
- Rows after cleaning: **{len(clean):,}** ({_percent(len(clean), raw_rows)} of raw)

Note: the workbook headers are `Price` and `Customer ID`; UCI's documentation calls them
`UnitPrice` and `CustomerID`. The column contents are the same.

## Missing values (raw)

{_markdown_table(["Column", "Missing", "Share"], missing_rows)}

## Data quality checks (raw)

{duplicates_section}

## Time coverage

- Calendar days spanned: **{calendar_days:,}**
- Days with at least one sale line: **{distinct_dates:,}**
- The retailer did not trade every day. Saturday has almost no transactions and many
  Sundays and public holidays are empty; those gaps are genuine closures, not missing data.

{weekday_section}

## Cleaning rules applied

{log_section}

- `revenue = quantity * unit_price`, rounded to 2 decimals.
- `is_service_line` flags non-merchandise stock codes ({", ".join(sorted(SERVICE_STOCK_CODES))}).
  These lines stay in `transactions_clean.csv.gz` but are excluded from the sales aggregates.
- Guest checkouts (missing Customer ID) are kept in the transaction table because they
  are real revenue; they are excluded from customer-level features.

## Processed outputs

{_markdown_table(["File", "Rows", "Columns", "Contents"], output_rows)}

- Clean transactions: **{len(clean):,}** lines, **{identified:,}** identified customers,
  **{guest_lines:,}** guest lines, **{service_lines:,}** service lines.
- Customer features reference date: **{reference_date:%Y-%m-%d}** (last transaction in the data).
  `recency_days` is days since each customer's last purchase on that date.

## Module readiness

| Module | Columns available | Target |
|---|---|---|
| Churn prediction | `customer_rfm.csv`: customer_id, recency_days, frequency, monetary, tenure_days, avg_order_value, avg_days_between_orders, n_distinct_products | **Not provided by the dataset.** A behavioural label must be derived (e.g. no purchase in a holdout window after a chosen cutoff). |
| Customer segmentation | `customer_rfm.csv`: customer_id, recency_days, frequency, monetary (+ supporting features) | Not applicable (unsupervised). |
| Sales forecasting | `daily_sales.csv` / `monthly_sales.csv`: date, revenue, units_sold, n_invoices; `transactions_clean.csv.gz` adds stock_code and description | Not applicable (regression on observed revenue). |

## Limitations

1. **Single retailer, single market.** A UK online giftware wholesaler, mostly UK customers
   ({_percent(int((raw["Country"] == "United Kingdom").sum()), raw_rows)} of raw lines). Findings will not
   generalise to other retailers or markets.
2. **No churn label.** The dataset has no retention/attrition column; churn must be defined
   from purchase behaviour, so label quality depends on the chosen cutoff and window.
3. **No product category.** Only stock codes and free-text descriptions exist; category
   groupings would have to be derived from descriptions.
4. **No cost, margin, stock or returns detail.** Cancellations are present but item-level
   return reasons are not; revenue is gross of returns after cancellations are dropped.
5. **Wholesale order sizes.** Quantities reach tens of thousands of units, so averages are
   skewed by a small number of large trade customers.
6. **Time span is short for forecasting.** 25 months supports daily/monthly models but not
   multi-year seasonality; December 2011 is truncated on the 9th.
7. **Data quality issues remain.** Free-text descriptions are inconsistent for the same
   stock code, stock codes mix upper and lower case (e.g. `85123A` / `85123a`), and about
   23% of raw lines have no Customer ID.
"""


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw files ...")
    raw = load_raw()
    print(f"  {len(raw):,} raw rows from {raw['source_sheet'].nunique()} sheets")

    print("Cleaning ...")
    clean, log = clean_transactions(raw)
    for step in log:
        print(f"  {step['step']}: {step['rows_before']:,} -> {step['rows_after']:,}")

    reference_date = clean["invoice_datetime"].max()
    print(f"  cleaning complete: {len(clean):,} rows, reference date {reference_date:%Y-%m-%d}")

    print("Building feature tables ...")
    customer_features = build_customer_features(clean, reference_date=reference_date)
    daily_sales = build_daily_sales(clean)
    monthly_sales = build_monthly_sales(clean)

    outputs = {
        "transactions_clean.csv.gz": clean,
        "customer_rfm.csv": customer_features,
        "daily_sales.csv": daily_sales,
        "monthly_sales.csv": monthly_sales,
    }

    for filename, frame in outputs.items():
        path = PROCESSED_DATA_DIR / filename
        frame.to_csv(path, index=False, compression="gzip" if filename.endswith(".gz") else None)
        print(f"  wrote {path.relative_to(PROJECT_ROOT)} ({len(frame):,} rows, {frame.shape[1]} columns)")

    metadata = {
        "dataset": DATASET_NAME,
        "source": DATASET_SOURCE,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "download_url": DATASET_URL,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_date": reference_date.strftime("%Y-%m-%d"),
        "raw_sha256_zip": sha256_of(RAW_DATA_DIR / ZIP_NAME),
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "customers": int(customer_features.shape[0]),
        "cleaning_log": log,
        "outputs": {name: {"rows": len(frame), "columns": frame.shape[1]} for name, frame in outputs.items()},
    }
    metadata_path = PROCESSED_DATA_DIR / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"  wrote {metadata_path.relative_to(PROJECT_ROOT)}")

    report = build_report(raw, clean, log, outputs, reference_date)
    report_path = REPORTS_DIR / "data_audit.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  wrote {report_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
