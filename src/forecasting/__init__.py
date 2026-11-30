"""Sales forecasting (weekly supervised regression).

Explicitly regression on engineered time features - lagged revenue, rolling
means and calendar position - not ARIMA/ETS. Forecasts are recursive, so
uncertainty grows with the horizon.

Modules
-------
config        granularity, lags, split, horizon, tuning grid
dataset       daily -> weekly aggregation, feature table, chronological split
evaluate      RMSE, MAE, MAPE (with zero-actual handling)
models        Linear Regression, Random Forest tuning, naive benchmarks
forecast      feature specification and recursive multi-step forecasting
plots         series overview, actual vs predicted, model comparison, forecast
train         end-to-end CLI: train, evaluate, forecast, save, report
report        renders outputs/reports/forecasting_report.md
predict       SalesForecaster for reusable forecasts
"""

from src.forecasting.dataset import build_learning_table

__all__ = ["build_learning_table"]
