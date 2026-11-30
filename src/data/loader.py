"""Helpers for reading datasets from the project's data directories.

These functions only handle file access and give clear error messages. All
cleaning and feature engineering belongs in ``src/preprocessing``.
"""

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

# Dtypes cannot be inferred reliably from CSV (invoice numbers become integers,
# customer_id becomes a float because of guest lines), so each processed file
# declares the columns that must be read back explicitly.
PROCESSED_DTYPES: dict[str, dict[str, str]] = {
    "transactions_clean.csv.gz": {
        "invoice": "string",
        "stock_code": "string",
        "invoice_datetime": "datetime64[ns]",
        "customer_id": "Int64",
    },
    "customer_rfm.csv": {
        "customer_id": "Int64",
        "first_purchase": "datetime64[ns]",
        "last_purchase": "datetime64[ns]",
    },
    "daily_sales.csv": {"date": "datetime64[ns]"},
}


def list_datasets(directory: Path = RAW_DATA_DIR) -> list[str]:
    """Return the filenames available in a data directory, sorted."""
    if not directory.exists():
        return []
    return sorted(path.name for path in directory.glob("*.csv*"))


def load_dataset(
    filename: str,
    directory: Path = RAW_DATA_DIR,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Load a CSV dataset from ``data/raw`` (or another directory) as a DataFrame.

    Raises
    ------
    FileNotFoundError
        If the file is missing, listing the CSV files that *are* available.
    """
    path = directory / filename
    if not path.exists():
        available = list_datasets(directory)
        hint = ", ".join(available) if available else "none found"
        raise FileNotFoundError(
            f"Dataset '{filename}' not found in {directory}. "
            f"Available CSV files: {hint}. "
            "Run `python -m src.preprocessing.prepare_data` to build the processed data."
        )
    return pd.read_csv(path, **read_csv_kwargs)


def load_processed_dataset(filename: str, **read_csv_kwargs) -> pd.DataFrame:
    """Load a prepared dataset from ``data/processed`` with correct column types."""
    frame = load_dataset(filename, directory=PROCESSED_DATA_DIR, **read_csv_kwargs)
    for column, dtype in PROCESSED_DTYPES.get(filename, {}).items():
        if column in frame.columns:
            frame[column] = frame[column].astype(dtype)
    return frame
