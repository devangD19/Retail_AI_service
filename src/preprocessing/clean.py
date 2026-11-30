"""Cleaning rules for the raw UCI Online Retail II transaction lines.

The raw workbook uses column names that differ from UCI's documentation, and it
mixes genuine sales with cancellations, accounting adjustments and service
charges. The functions here record every rule they apply so the preparation
report can show exactly how many rows each rule removed.
"""

from __future__ import annotations

import pandas as pd

# Raw workbook headers -> consistent snake_case names used everywhere downstream.
RAW_COLUMN_MAP: dict[str, str] = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_datetime",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}

OUTPUT_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_datetime",
    "unit_price",
    "customer_id",
    "country",
    "revenue",
    "is_service_line",
]

# Stock codes that are not merchandise: postage, manual entries, discounts,
# samples, bank charges, adjustments and commissions. Kept in the cleaned data
# but flagged, so sales aggregates can exclude them.
SERVICE_STOCK_CODES = frozenset(
    {
        "POST",
        "DOT",
        "C2",
        "D",
        "M",
        "S",
        "BANK CHARGES",
        "ADJUST",
        "ADJUST2",
        "AMAZONFEE",
        "CRUK",
        "B",
        "TEST001",
        "TEST002",
    }
)


def standardise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename the raw headers and keep only the documented columns."""
    renamed = frame.rename(columns=RAW_COLUMN_MAP)
    missing = [column for column in RAW_COLUMN_MAP.values() if column not in renamed.columns]
    if missing:
        raise KeyError(f"Expected columns missing from the raw data: {missing}")
    return renamed[list(RAW_COLUMN_MAP.values())].copy()


def clean_transactions(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, int | str]]]:
    """Apply the cleaning rules and return the cleaned frame plus a step log.

    Rules, in order:
    1. remove exact duplicate rows (the two source sheets overlap 1-9 Dec 2010)
    2. parse ``InvoiceDate`` into a datetime column
    3. drop cancellations (invoice numbers starting with ``C``) and
             accounting adjustments (starting with ``A``)
    4. keep lines with ``quantity > 0`` and ``unit_price > 0``
    5. add ``revenue = quantity * unit_price`` and an ``is_service_line`` flag
    """
    log: list[dict[str, int | str]] = []
    frame = standardise_columns(raw)

    def record(step: str, before: int, after: int) -> None:
        log.append({"step": step, "rows_before": before, "rows_after": after, "removed": before - after})

    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    record("Remove exact duplicate rows", before, len(frame))

    before = len(frame)
    frame["invoice_datetime"] = pd.to_datetime(frame["invoice_datetime"], errors="raise")
    record("Parse InvoiceDate as datetime", before, len(frame))

    before = len(frame)
    invoice_upper = frame["invoice"].astype(str).str.strip().str.upper()
    frame = frame[~invoice_upper.str.startswith(("C", "A"))].reset_index(drop=True)
    record("Drop cancellations (C...) and adjustments (A...)", before, len(frame))

    before = len(frame)
    frame = frame[frame["quantity"] > 0].reset_index(drop=True)
    record("Keep quantity > 0", before, len(frame))

    before = len(frame)
    frame = frame[frame["unit_price"] > 0].reset_index(drop=True)
    record("Keep unit_price > 0", before, len(frame))

    frame["description"] = frame["description"].str.strip()
    frame["stock_code"] = frame["stock_code"].astype(str).str.strip()
    frame["country"] = frame["country"].astype(str).str.strip()
    frame["customer_id"] = frame["customer_id"].astype("Int64")
    frame["quantity"] = frame["quantity"].astype("int64")
    frame["unit_price"] = frame["unit_price"].astype("float64")
    frame["revenue"] = (frame["quantity"] * frame["unit_price"]).round(2)
    frame["is_service_line"] = frame["stock_code"].str.upper().isin(SERVICE_STOCK_CODES)

    return frame[OUTPUT_COLUMNS].reset_index(drop=True), log
