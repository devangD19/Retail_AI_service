"""Data-quality inspection: dtypes, missing values, duplicates, invalid values, outliers.

The functions here only *describe* the data. Any change to the records belongs in
``src/preprocessing/clean.py`` so that the cleaning rules stay in one place and
each rule is logged in the audit report.

Everything is written against the raw column names produced by
``src.data.ingest`` so the checks can run before cleaning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.preprocessing.clean import SERVICE_STOCK_CODES

# The dataset documents a transaction period of 1 Dec 2009 - 9 Dec 2011.
# Dates outside it indicate a parsing or data-entry error. The upper bound is the
# end of 9 Dec 2011 so that the day's later invoice times are inside the range.
EXPECTED_DATE_RANGE = (pd.Timestamp("2009-12-01 00:00:00"), pd.Timestamp("2011-12-09 23:59:59"))

# Columns whose *meaning* is categorical even though pandas may store them as
# numbers (invoice numbers and customer ids are identifiers, not quantities).
LOGICAL_TYPES: dict[str, str] = {
    "Invoice": "identifier (categorical)",
    "StockCode": "identifier (categorical)",
    "Description": "categorical (free text)",
    "Quantity": "numerical (discrete)",
    "InvoiceDate": "datetime",
    "Price": "numerical (continuous)",
    "Customer ID": "identifier (categorical)",
    "Country": "categorical",
    "source_sheet": "categorical",
}

NUMERIC_COLUMNS = ["Quantity", "Price"]


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per column: pandas dtype, logical type, missing share and cardinality."""
    rows = []
    for column in frame.columns:
        series = frame[column]
        missing = int(series.isna().sum())
        rows.append(
            {
                "column": column,
                "pandas_dtype": str(series.dtype),
                "logical_type": LOGICAL_TYPES.get(column, "numerical"),
                "non_null": int(series.notna().sum()),
                "missing": missing,
                "missing_pct": round(100 * missing / len(frame), 2) if len(frame) else 0.0,
                "unique_values": int(series.nunique(dropna=True)),
                "example": next((str(v) for v in series.dropna().head(1)), ""),
            }
        )
    return pd.DataFrame(rows)


def missing_value_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing counts and shares, plus the decision taken for each column.

    The decisions are the ones actually implemented in ``clean.py``; they are
    repeated here so the EDA report can state them next to the numbers.
    """
    decisions = {
        "Customer ID": (
            "Kept as missing. Guest checkouts are real revenue, so the lines stay in the "
            "transaction table and are excluded from customer-level features."
        ),
        "Description": (
            "Kept as missing. The description is free text and not needed for any "
            "aggregate; stock_code identifies the product."
        ),
    }
    rows = []
    for column in frame.columns:
        missing = int(frame[column].isna().sum())
        rows.append(
            {
                "column": column,
                "missing": missing,
                "missing_pct": round(100 * missing / len(frame), 2),
                "decision": decisions.get(column, "No missing values." if missing == 0 else "Reviewed."),
            }
        )
    return pd.DataFrame(rows).sort_values("missing", ascending=False).reset_index(drop=True)


def duplicate_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicates and duplicates on the natural invoice-line key."""
    key = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
    rows = [
        {
            "check": "Exact duplicate rows",
            "count": int(raw.drop(columns=["source_sheet"], errors="ignore").duplicated().sum()),
            "action": "Dropped once, before any other rule.",
        }
    ]
    if set(key).issubset(raw.columns):
        duplicates_on_key = int(raw.duplicated(subset=key).sum())
        rows.append(
            {
                "check": "Duplicate invoice line (same invoice, product, quantity, time, price)",
                "count": duplicates_on_key,
                "action": "Covered by the exact-duplicate rule; the remainder are genuine repeated lines.",
            }
        )
    rows.append(
        {
            "check": "Invoices with more than one customer id",
            "count": int(raw.groupby("Invoice")["Customer ID"].nunique().gt(1).sum()),
            "action": "None; kept as-is. Orders can contain guest and identified lines.",
        }
    )
    return pd.DataFrame(rows)


def invalid_value_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Rule violations in the raw data and how each one is handled."""
    invoice = raw["Invoice"].astype(str).str.strip()
    stock = raw["StockCode"].astype(str).str.strip()
    dates = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    customer = pd.to_numeric(raw["Customer ID"], errors="coerce")

    rules = [
        (
            "Cancellation invoice (starts with C)",
            int(invoice.str.upper().str.startswith("C").sum()),
            "Dropped: negative quantities that would distort sales and RFM.",
        ),
        (
            "Accounting adjustment invoice (starts with A)",
            int(invoice.str.upper().str.startswith("A").sum()),
            "Dropped: not a customer purchase.",
        ),
        (
            "Quantity <= 0",
            int((raw["Quantity"] <= 0).sum()),
            "Dropped after cancellations are removed (remaining are stock corrections).",
        ),
        (
            "Price <= 0",
            int((raw["Price"] <= 0).sum()),
            "Dropped: zero/free lines carry no revenue signal.",
        ),
        (
            "InvoiceDate that cannot be parsed",
            int(dates.isna().sum()),
            "Parsed with errors='raise' in cleaning; none tolerated.",
        ),
        (
            "InvoiceDate outside the documented period",
            int(((dates < EXPECTED_DATE_RANGE[0]) | (dates > EXPECTED_DATE_RANGE[1])).sum()),
            "None tolerated. All dates fall inside the period.",
        ),
        (
            "Customer ID that is not a whole number",
            int((customer.notna() & (customer % 1 != 0)).sum()),
            "Cast to nullable Int64; non-integers would be nulled out.",
        ),
        (
            "Stock code that is not merchandise (postage, manual, bank charges, ...)",
            int(stock.str.upper().isin(SERVICE_STOCK_CODES).sum()),
            "Flagged is_service_line=True; kept in transactions, excluded from sales aggregates.",
        ),
        (
            "Missing Description",
            int(raw["Description"].isna().sum()),
            "Not used to drop rows; every one of these lines also has Price <= 0 and is "
            "removed by that rule.",
        ),
    ]
    return pd.DataFrame(rules, columns=["rule", "count", "action"])


def iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> tuple[float, float]:
    """Tukey fences: Q1 - k*IQR and Q3 + k*IQR, ignoring missing values."""
    values = series.dropna().astype(float)
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr)


def outlier_report(
    frame: pd.DataFrame,
    columns: dict[str, str],
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """IQR outlier counts per column, with the handling decision.

    ``columns`` maps column name to the reason the decision was made.
    """
    rows = []
    for column, note in columns.items():
        values = frame[column].dropna().astype(float)
        lower, upper = iqr_bounds(values, multiplier)
        outliers = int(((values < lower) | (values > upper)).sum())
        rows.append(
            {
                "column": column,
                "q1": round(float(values.quantile(0.25)), 2),
                "median": round(float(values.median()), 2),
                "q3": round(float(values.quantile(0.75)), 2),
                "upper_fence": round(upper, 2),
                "outliers": outliers,
                "outlier_pct": round(100 * outliers / len(values), 2),
                "max": round(float(values.max()), 2),
                "handling": note,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class OutlierPolicy:
    """How outliers are treated in this project, in one place.

    Outliers are *not* deleted or clipped: in this dataset they are genuine
    wholesale orders, and removing them would delete real revenue and real
    customers. They are measured, reported, and handled at the point of use
    (log scales in plots, robust scaling / log transforms before modelling).
    """

    multiplier: float = 1.5
    retains_records: bool = True
    rationale: str = (
        "Outliers are kept. They correspond to genuine wholesale orders; deleting or "
        "clipping them would remove real revenue and customers. They are reported here, "
        "plotted on log scales, and should be log-transformed or robustly scaled before "
        "distance-based or linear modelling."
    )
