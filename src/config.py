"""Central project configuration: filesystem paths and shared constants.

Every module imports paths from here instead of hard-coding relative paths,
so scripts work the same whether they are launched from the project root,
from a notebook, or from the Streamlit app.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
MODELS_DIR: Path = PROJECT_ROOT / "models"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
"""Seed used for every train/test split and model so results are reproducible."""


def ensure_directories() -> None:
    """Create the project's data/model/output directories if they are missing."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
