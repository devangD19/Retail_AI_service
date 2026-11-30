"""Configuration for the sales forecasting module.

The model is **supervised regression on engineered time features**, not a
classical time-series model (no ARIMA/ETS). The settings here fix the
granularity, the feature windows, the chronological split and the forecast
horizon.
"""

from __future__ import annotations

GRANULARITY: str = "weekly"
"""Weeks ending Sunday. Justified in ``dataset.granularity_report``:
104 complete weeks, versus 25 months (too few to train and test) or 739 days
with 135 closure days and a strong weekday cycle."""

RESAMPLE_RULE: str = "W-SUN"
TARGET: str = "revenue"

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
LAGS: list[int] = [1, 2, 3, 4]
"""Recent weekly revenue. Deeper lags are left out because only 104 weeks exist."""

ROLLING_WINDOWS: list[int] = [4, 12]
"""Short- and medium-term level, always computed from data strictly before the row."""

SEASONAL_LAG: int = 52
"""Weeks in a year, used only by the seasonal-naive benchmark."""

# ---------------------------------------------------------------------------
# Split, validation and forecast
# ---------------------------------------------------------------------------
TEST_WEEKS: int = 20
"""Last 20 complete weeks are held out. They are chosen by date, never shuffled."""

CV_SPLITS: int = 4
"""Rolling-origin (TimeSeriesSplit) folds used for Random Forest tuning."""

HORIZON_WEEKS: int = 8
INTERVAL_LOWER: float = 0.10
INTERVAL_UPPER: float = 0.90
"""Empirical interval from the test residuals, reported as approximate."""

RF_PARAM_GRID: dict[str, list] = {
    "model__max_depth": [None, 4, 8],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.6, 1.0],
}
