"""Regression metrics for the sales forecast."""

from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict[str, float | int]:
    """RMSE, MAE and MAPE, with the number of excluded zero actuals reported.

    MAPE is undefined when the actual value is zero (the weekly series contains
    two closure weeks), so those rows are excluded and counted rather than
    silently turning the metric into infinity.
    """
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    errors = actual - predicted

    non_zero = actual != 0
    excluded = int((~non_zero).sum())

    mape = (
        float(np.mean(np.abs(errors[non_zero] / actual[non_zero])) * 100)
        if non_zero.any()
        else float("nan")
    )

    return {
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "mape": mape,
        "n_obs": int(len(actual)),
        "n_excluded_zero_actuals": excluded,
        "bias": float(np.mean(predicted - actual)),
    }


def metrics_table(results: dict[str, dict]) -> list[dict[str, object]]:
    """One row per model, ready for a DataFrame or the Markdown report."""
    return [
        {
            "model": name,
            "rmse": values["rmse"],
            "mae": values["mae"],
            "mape": values["mape"],
            "bias": values["bias"],
        }
        for name, values in results.items()
    ]
