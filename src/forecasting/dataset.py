"""Build the weekly sales series and its supervised learning table.

Granularity decision, from the data itself:

- daily: 739 rows, but 135 of them are closure days with zero revenue and the
  weekday cycle dominates the signal;
- monthly: 25 rows - too few to train, validate and test a supervised model;
- weekly: 104 complete weeks (weeks ending Sunday), no zero-revenue week inside
  the holdout period, and enough rows for lags and a chronological split.

Weeks are trimmed to those with seven calendar days, because the first and last
weeks of the extract are partial and would make the target inconsistent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.loader import load_processed_dataset
from src.forecasting.config import (
    LAGS,
    RESAMPLE_RULE,
    ROLLING_WINDOWS,
    TARGET,
    TEST_WEEKS,
)

MAX_WARMUP_ROWS: int = max(max(LAGS), max(ROLLING_WINDOWS))


def load_daily_sales() -> pd.DataFrame:
    """Load the daily merchandise sales table with a proper datetime index."""
    daily = load_processed_dataset("daily_sales.csv")
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def build_weekly_sales(daily: pd.DataFrame, rule: str = RESAMPLE_RULE) -> pd.DataFrame:
    """Aggregate daily sales into complete weeks ending on Sunday."""
    indexed = daily.set_index("date")

    weekly = indexed.resample(rule).agg(
        revenue=(TARGET, "sum"),
        n_invoices=("n_invoices", "sum"),
        n_customers=("n_customers", "sum"),
        units_sold=("units_sold", "sum"),
        days_covered=(TARGET, "size"),
    )

    # Keep only weeks that contain all seven calendar days.
    weekly = weekly[weekly["days_covered"] == 7].copy()
    weekly["revenue"] = weekly["revenue"].round(2)
    weekly.index.name = "week_end"
    weekly["week_start"] = weekly.index - pd.Timedelta(days=6)

    if weekly.empty:
        raise ValueError("No complete weeks were produced from the daily series")

    # A regular series is required for lag features to mean what they say.
    expected = pd.date_range(weekly.index.min(), weekly.index.max(), freq=rule)
    if len(expected) != len(weekly):
        raise ValueError("Weekly series has gaps; lag features would be misaligned")

    return weekly.reset_index()


def build_feature_frame(weekly: pd.DataFrame) -> pd.DataFrame:
    """Turn the weekly series into a supervised table with time-based features.

    Every predictor for week *t* uses only information available before *t*:
    lags are shifted, rolling means are shifted by one week, and the calendar
    features are known in advance. The current week's revenue is never an input.
    """
    frame = weekly.copy().set_index("week_end").sort_index()
    revenue = frame[TARGET].astype(float)

    features = pd.DataFrame(index=frame.index)
    for lag in LAGS:
        features[f"lag_{lag}"] = revenue.shift(lag)
    for window in ROLLING_WINDOWS:
        features[f"rolling_mean_{window}"] = revenue.shift(1).rolling(window).mean()

    # Trend and calendar position (known for future weeks too).
    features["trend"] = np.arange(len(features), dtype=float)
    week_of_year = frame.index.isocalendar().week.astype("int64").to_numpy()
    features["week_sin"] = np.sin(2 * np.pi * week_of_year / 52.18)
    features["week_cos"] = np.cos(2 * np.pi * week_of_year / 52.18)
    features["week_of_year"] = week_of_year.astype(float)

    supervised = features.copy()
    supervised[TARGET] = revenue
    supervised = supervised.dropna()
    supervised.index.name = "week_end"
    return supervised


def chronological_split(
    supervised: pd.DataFrame, test_weeks: int = TEST_WEEKS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date: the first rows train, the last ``test_weeks`` rows test."""
    if test_weeks >= len(supervised):
        raise ValueError(
            f"test_weeks={test_weeks} leaves no training rows ({len(supervised)} available)"
        )
    train = supervised.iloc[:-test_weeks]
    test = supervised.iloc[-test_weeks:]
    return train, test


def feature_columns(supervised: pd.DataFrame) -> list[str]:
    """Feature order used by both models and by the saved feature specification."""
    return [column for column in supervised.columns if column != TARGET]


def granularity_report(daily: pd.DataFrame, weekly: pd.DataFrame) -> dict[str, object]:
    """Numbers that justify the weekly choice, for the report and the viva."""
    monthly = daily.set_index("date")[TARGET].resample("MS").sum()
    return {
        "daily_rows": int(len(daily)),
        "daily_zero_days": int((daily[TARGET] == 0).sum()),
        "monthly_rows": int(len(monthly)),
        "weekly_rows": int(len(weekly)),
        "weekly_start": str(weekly["week_end"].min().date()),
        "weekly_end": str(weekly["week_end"].max().date()),
        "weekly_zero_weeks": [str(date.date()) for date in weekly.loc[weekly[TARGET] == 0, "week_end"]],
        "weekly_mean": float(weekly[TARGET].mean()),
        "weekly_median": float(weekly[TARGET].median()),
        "weekly_min": float(weekly[TARGET].min()),
        "weekly_max": float(weekly[TARGET].max()),
    }


def build_learning_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: daily -> weekly, weekly -> supervised table."""
    daily = load_daily_sales()
    weekly = build_weekly_sales(daily)
    supervised = build_feature_frame(weekly)
    return weekly, supervised, daily
