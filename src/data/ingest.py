"""Convert the raw UCI Online Retail II workbook into CSV files.

The downloaded ``.xlsx`` workbook in ``data/raw/`` is kept untouched as the
original source. Reading a one-million-row Excel file is slow, so this module
writes one gzipped CSV per worksheet, keeping the original column names and
values. It performs no cleaning - that belongs in ``src/preprocessing``.

Usage (from the project root):

    python -m src.data.ingest
"""

import re
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR

WORKBOOK_PATH: Path = RAW_DATA_DIR / "online_retail_II.xlsx"


def _slugify(sheet_name: str) -> str:
    """Turn a worksheet name such as 'Year 2009-2010' into 'year_2009_2010'."""
    return re.sub(r"[^a-z0-9]+", "_", sheet_name.lower()).strip("_")


def convert_workbook(
    workbook_path: Path = WORKBOOK_PATH,
    output_dir: Path = RAW_DATA_DIR,
    overwrite: bool = False,
) -> list[Path]:
    """Write one ``<sheet name>.csv.gz`` file per worksheet.

    Returns the list of written CSV paths. Existing files are skipped unless
    ``overwrite`` is true.
    """
    if not workbook_path.exists():
        raise FileNotFoundError(
            f"Raw workbook not found: {workbook_path}. "
            "Download the UCI Online Retail II zip into data/raw/ first."
        )

    sheets = pd.read_excel(workbook_path, sheet_name=None, engine="openpyxl")
    written: list[Path] = []
    for sheet_name, frame in sheets.items():
        output_path = output_dir / f"{_slugify(sheet_name)}.csv.gz"
        if output_path.exists() and not overwrite:
            written.append(output_path)
            continue
        frame.to_csv(output_path, index=False, compression="gzip")
        written.append(output_path)
        print(f"{sheet_name!r}: {len(frame):,} rows x {frame.shape[1]} columns -> {output_path.name}")
    return written


if __name__ == "__main__":
    convert_workbook(overwrite=False)
