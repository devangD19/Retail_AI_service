"""Recursive multi-step forecasting with the saved feature specification.

The models predict one week from lagged revenue and calendar features. To go
further ahead, each prediction is appended to the history and used to build the
next row. Errors therefore compound: the further the horizon, the more the
forecast depends on its own output. This is a deliberate, documented limitation
of a regression approach - not a property of a proper state-space model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.forecasting.config import LAGS, ROLLING_WINDOWS


@dataclass(frozen=True)
class FeatureSpec:
    """Everything needed to rebuild the model's input from a revenue history."""

    lags: tuple[int, ...] = tuple(LAGS)
    rolling_windows: tuple[int, ...] = tuple(ROLLING_WINDOWS)
    feature_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def make_feature_row(history: pd.Series, week_end: pd.Timestamp) -> dict[str, float]:
    """Build one feature row from revenue strictly before ``week_end``."""
    values = history.to_numpy(dtype=float)
    row: dict[str, float] = {}

    for lag in LAGS:
        row[f"lag_{lag}"] = float(values[-lag])
    for window in ROLLING_WINDOWS:
        row[f"rolling_mean_{window}"] = float(np.mean(values[-window:]))

    row["trend"] = float(len(values))
    week_of_year = int(pd.Timestamp(week_end).isocalendar().week)
    row["week_sin"] = float(np.sin(2 * np.pi * week_of_year / 52.18))
    row["week_cos"] = float(np.cos(2 * np.pi * week_of_year / 52.18))
    row["week_of_year"] = float(week_of_year)
    return row


def recursive_forecast(
    model,
    revenue: pd.Series,
    horizon: int,
    feature_names: list[str] | tuple[str, ...],
    interval: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Forecast ``horizon`` weeks after the last observation, one week at a time."""
    if not isinstance(revenue.index, pd.DatetimeIndex):
        raise TypeError("revenue must be indexed by week-end dates")

    history = revenue.sort_index().astype(float).copy()
    if len(history) < max(max(LAGS), max(ROLLING_WINDOWS)):
        raise ValueError("Not enough weekly history to build the lag features")

    rows = []
    for _ in range(horizon):
        next_week = history.index[-1] + pd.Timedelta(days=7)
        features = make_feature_row(history, next_week)
        X = pd.DataFrame([features])[list(feature_names)]
        prediction = float(model.predict(X)[0])

        record = {
            "week_end": next_week,
            "forecast_revenue": prediction,
        }
        if interval is not None:
            record["lower"] = prediction + interval[0]
            record["upper"] = prediction + interval[1]
        rows.append(record)

        history.loc[next_week] = prediction

    forecast = pd.DataFrame(rows)
    forecast["week_start"] = forecast["week_end"] - pd.Timedelta(days=6)
    return forecast


def residual_interval(residuals, lower: float = 0.10, upper: float = 0.90) -> tuple[float, float]:
    """Empirical interval from test residuals (approximate, constant with horizon)."""
    values = np.asarray(residuals, dtype=float)
    return float(np.quantile(values, lower)), float(np.quantile(values, upper))
