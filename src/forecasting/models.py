"""Candidate models and benchmark rules.

Two trained models are compared:

- **Linear Regression** on the engineered features - the transparent baseline;
- **Random Forest Regressor** - the stronger, non-linear candidate.

Two rule-based benchmarks are added for context, because on strongly seasonal
retail data a simple "same week last year" rule is often hard to beat:

- **naive**: next week equals the previous week;
- **seasonal naive**: next week equals the same week 52 weeks earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE
from src.forecasting.config import CV_SPLITS, RF_PARAM_GRID


def build_linear_regression() -> Pipeline:
    """Scale the features (lags and trend differ in magnitude), then fit OLS."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def build_random_forest() -> Pipeline:
    """A single-step pipeline keeps tuning keys identical to the baseline."""
    return Pipeline(
        steps=[
            (
                "model",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            )
        ]
    )


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Small grid search with rolling-origin validation on the training rows only."""
    search = GridSearchCV(
        build_random_forest(),
        param_grid=RF_PARAM_GRID,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=CV_SPLITS),
        refit=True,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    return search


def naive_forecast(revenue: pd.Series, lag: int = 1) -> pd.Series:
    """Prediction for each week equal to the value ``lag`` weeks earlier."""
    return revenue.shift(lag)


def aligned_naive(revenue: pd.Series, index: pd.DatetimeIndex, lag: int) -> np.ndarray:
    """Naive rule values aligned to the requested weeks, raises if history is short."""
    shifted = revenue.shift(lag)
    missing = shifted.reindex(index).isna()
    if missing.any():
        raise ValueError(
            f"Naive lag={lag} has no history for {int(missing.sum())} week(s) of the target index"
        )
    return shifted.reindex(index).to_numpy()
