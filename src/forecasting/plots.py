"""Figures for the forecasting module.

Four questions: what does the weekly series look like, how close are the test
predictions, which model wins on which error metric, and what does the future
forecast look like next to recent history.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.forecasting.config import TARGET
from src.preprocessing.eda import ACCENT, save_figure, setup_style

MODEL_COLORS = {
    "Linear Regression": "#2a6f97",
    "Random Forest": "#3d8b8b",
    "Seasonal naive (52 weeks)": "#c46a2f",
    "Naive (last week)": "#9c9c9c",
}


def plot_weekly_overview(weekly: pd.DataFrame, test_start: pd.Timestamp) -> plt.Figure:
    """Weekly revenue with a 4-week mean, and monthly totals for seasonality."""
    weekly = weekly.copy()
    weekly["rolling_4"] = weekly[TARGET].rolling(4).mean()
    monthly = (
        weekly.set_index("week_end")[TARGET].resample("MS").sum() / 1000
    )

    figure, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(weekly["week_end"], weekly[TARGET] / 1000, color="#9ecae1", linewidth=1.4, label="Weekly revenue")
    axes[0].plot(weekly["week_end"], weekly["rolling_4"] / 1000, color=ACCENT, linewidth=2, label="4-week mean")
    axes[0].axvspan(test_start, weekly["week_end"].max(), color="#f0d9c8", alpha=0.5, label="Holdout period")
    axes[0].set_ylabel("£ thousands per week")
    axes[0].set_title("Weekly merchandise revenue (weeks ending Sunday)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)

    axes[1].bar(monthly.index, monthly.values, width=20, color="#6baed6")
    axes[1].set_ylabel("£ thousands per month")
    axes[1].set_title("Monthly totals (summed from weekly values): the Oct-Nov peak and the New Year closure")
    axes[1].tick_params(axis="x", labelsize=8)
    figure.tight_layout()
    return figure


def plot_actual_vs_predicted(test: pd.DataFrame) -> plt.Figure:
    """Actual revenue against each model's one-week-ahead test prediction.

    ``test`` holds ``week_end`` and ``actual_revenue`` plus one prediction column
    per model, as written by ``train.run``.
    """
    figure, axis = plt.subplots(figsize=(11.5, 4.8))
    actual_column = "actual_revenue" if "actual_revenue" in test.columns else TARGET
    axis.plot(test["week_end"], test[actual_column] / 1000, color="black", linewidth=2.2, label="Actual")

    for column, label in (
        ("pred_random_forest", "Random Forest"),
        ("pred_linear_regression", "Linear Regression"),
        ("pred_seasonal_naive", "Seasonal naive (52 weeks)"),
    ):
        if column in test.columns:
            axis.plot(
                test["week_end"],
                test[column] / 1000,
                linewidth=1.6,
                linestyle="--",
                color=MODEL_COLORS[label],
                label=label,
            )

    axis.set_ylabel("£ thousands per week")
    axis.set_title("One-week-ahead predictions on the held-out weeks")
    axis.legend(frameon=False, fontsize=8.5, ncol=2)
    figure.tight_layout()
    return figure


def plot_model_comparison(metrics: pd.DataFrame) -> plt.Figure:
    """RMSE and MAE in pounds, MAPE in percent - separate scales, not one axis."""
    metrics = metrics.set_index("model")
    order = metrics["rmse"].sort_values().index
    positions = np.arange(len(order))
    colors = [MODEL_COLORS.get(name, "#8b1a1a") for name in order]

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4))

    axes[0].barh(positions, metrics.loc[order, "rmse"] / 1000, color=colors)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels(order, fontsize=8.5)
    axes[0].set_xlabel("RMSE, £ thousands")
    axes[0].set_title("RMSE (lower is better)")
    axes[0].invert_yaxis()

    axes[1].barh(positions, metrics.loc[order, "mae"] / 1000, color=colors)
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("MAE, £ thousands")
    axes[1].set_title("MAE (lower is better)")
    axes[1].invert_yaxis()

    axes[2].barh(positions, metrics.loc[order, "mape"], color=colors)
    axes[2].set_yticks(positions)
    axes[2].set_yticklabels([])
    axes[2].set_xlabel("MAPE, %")
    axes[2].set_title("MAPE (lower is better)")
    axes[2].invert_yaxis()

    for axis, column, scale in ((axes[0], "rmse", 1000), (axes[1], "mae", 1000), (axes[2], "mape", 1)):
        axis.set_xlim(0, metrics[column].max() / scale * 1.18)
        for position, name in enumerate(order):
            value = metrics.loc[name, column] / scale
            axis.annotate(
                f"{value:.1f}" if column == "mape" else f"{value:.0f}",
                xy=(value, position),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )

    figure.suptitle("Holdout error by model", y=1.02)
    figure.tight_layout()
    return figure


def plot_future_forecast(weekly: pd.DataFrame, future: pd.DataFrame, history_weeks: int = 26) -> plt.Figure:
    """Recent history, the recursive forecast, and its approximate interval."""
    history = weekly.tail(history_weeks)

    figure, axis = plt.subplots(figsize=(11.5, 5.0))
    axis.plot(history["week_end"], history[TARGET] / 1000, color="black", linewidth=2, label="Observed")
    axis.plot(
        future["week_end"],
        future["forecast_revenue"] / 1000,
        color=ACCENT,
        linewidth=2,
        marker="o",
        markersize=4,
        label="Forecast",
    )
    if {"lower", "upper"}.issubset(future.columns):
        axis.fill_between(
            future["week_end"],
            future["lower"] / 1000,
            future["upper"] / 1000,
            color=ACCENT,
            alpha=0.18,
            label="Approximate 80% interval",
        )
    axis.axvline(history["week_end"].max(), color="grey", linestyle=":", linewidth=1)
    axis.set_ylabel("£ thousands per week")
    axis.set_title("Recursive forecast after the last complete week")
    axis.legend(frameon=False, loc="upper left", fontsize=9)
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


__all__ = [
    "plot_actual_vs_predicted",
    "plot_future_forecast",
    "plot_model_comparison",
    "plot_weekly_overview",
    "save_figure",
    "setup_style",
]
