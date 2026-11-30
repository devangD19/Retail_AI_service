"""Train, evaluate and save the weekly sales forecaster.

Usage (from the project root):

    python -m src.forecasting.train

Steps: build the weekly series, engineer lag/calendar features, split by date,
fit a Linear Regression baseline and a tuned Random Forest, score both against
two naive benchmarks on the held-out weeks, refit the winner on all labelled
weeks, produce a recursive 8-week forecast, and write the artifacts, metrics,
figures and report.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_STATE, REPORTS_DIR, ensure_directories
from src.forecasting.config import (
    HORIZON_WEEKS,
    INTERVAL_LOWER,
    INTERVAL_UPPER,
    SEASONAL_LAG,
    TARGET,
    TEST_WEEKS,
)
from src.forecasting.dataset import (
    build_learning_table,
    chronological_split,
    feature_columns,
    granularity_report,
)
from src.forecasting.evaluate import metrics_table, regression_metrics
from src.forecasting.forecast import FeatureSpec, recursive_forecast, residual_interval
from src.forecasting.models import (
    aligned_naive,
    build_linear_regression,
    tune_random_forest,
)
from src.forecasting.plots import (
    plot_actual_vs_predicted,
    plot_future_forecast,
    plot_model_comparison,
    plot_weekly_overview,
)
from src.preprocessing.eda import save_figure, setup_style

MODEL_FILENAME = "forecasting_model.joblib"
SPEC_FILENAME = "forecasting_feature_spec.joblib"
METADATA_FILENAME = "forecasting_metadata.json"

BENCHMARKS = {
    "Naive (last week)": "last week's revenue",
    "Seasonal naive (52 weeks)": "same week one year earlier",
}


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run() -> dict[str, object]:
    ensure_directories()
    setup_style()

    weekly, supervised, daily = build_learning_table()
    granularity = granularity_report(daily, weekly)
    print(
        f"Weekly series: {granularity['weekly_rows']} complete weeks, "
        f"{granularity['weekly_start']} to {granularity['weekly_end']}"
    )

    train, test = chronological_split(supervised, TEST_WEEKS)
    if not train.index.max() < test.index.min():
        raise ValueError("Chronological split is not ordered; time-series data must not be shuffled")

    features = feature_columns(supervised)
    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    print(f"Split: {len(train)} train weeks ({train.index.min().date()} -> {train.index.max().date()}), "
          f"{len(test)} test weeks ({test.index.min().date()} -> {test.index.max().date()})")

    revenue = weekly.set_index("week_end")[TARGET].astype(float)

    # --- Rule-based benchmarks ------------------------------------------------
    predictions = {
        "Naive (last week)": aligned_naive(revenue, test.index, lag=1),
        "Seasonal naive (52 weeks)": aligned_naive(revenue, test.index, lag=SEASONAL_LAG),
    }

    # --- Trained models -------------------------------------------------------
    linear = build_linear_regression().fit(X_train, y_train)
    predictions["Linear Regression"] = linear.predict(X_test)

    print("Tuning Random Forest ...")
    search = tune_random_forest(X_train, y_train)
    forest = search.best_estimator_
    predictions["Random Forest"] = forest.predict(X_test)
    cv_rmse = -float(search.best_score_)
    print(f"  best params: {search.best_params_} | CV RMSE £{cv_rmse:,.0f}")

    results = {name: regression_metrics(y_test, values) for name, values in predictions.items()}
    for name, metrics in results.items():
        print(f"  {name:28s} RMSE £{metrics['rmse']:,.0f} | MAE £{metrics['mae']:,.0f} | MAPE {metrics['mape']:.2f}%")

    trained = {name: results[name]["rmse"] for name in ("Linear Regression", "Random Forest")}
    selected_name = min(trained, key=trained.get)
    selected_model = forest if selected_name == "Random Forest" else linear
    print(f"Selected trained model: {selected_name}")

    # --- Test-period table and figures ---------------------------------------
    test_output = pd.DataFrame(
        {
            "week_end": test.index,
            "week_start": test.index - pd.Timedelta(days=6),
            "actual_revenue": y_test.to_numpy(),
            "pred_linear_regression": predictions["Linear Regression"],
            "pred_random_forest": predictions["Random Forest"],
            "pred_seasonal_naive": predictions["Seasonal naive (52 weeks)"],
            "pred_naive": predictions["Naive (last week)"],
        }
    )
    test_output.to_csv(REPORTS_DIR / "forecast_test_predictions.csv", index=False)

    save_figure(
        plot_weekly_overview(weekly, test_start=test.index.min()),
        "20_weekly_sales_overview.png",
    )
    save_figure(plot_actual_vs_predicted(test_output), "21_forecast_actual_vs_predicted.png")

    metrics_frame = pd.DataFrame(metrics_table(results))
    metrics_frame["n_excluded_zero_actuals"] = [
        results[name]["n_excluded_zero_actuals"] for name in metrics_frame["model"]
    ]
    metrics_frame.to_csv(REPORTS_DIR / "forecasting_metrics.csv", index=False)
    save_figure(plot_model_comparison(metrics_frame), "22_forecast_model_comparison.png")

    # --- Refit the winner on all labelled weeks, then forecast ----------------
    final_model = (
        linear.fit(supervised[features], supervised[TARGET])
        if selected_name == "Linear Regression"
        else forest.fit(supervised[features], supervised[TARGET])
    )

    residuals = y_test.to_numpy() - predictions[selected_name]
    interval = residual_interval(residuals, INTERVAL_LOWER, INTERVAL_UPPER)

    future = recursive_forecast(
        final_model,
        revenue=revenue,
        horizon=HORIZON_WEEKS,
        feature_names=features,
        interval=interval,
    )
    future["week_start"] = future["week_end"] - pd.Timedelta(days=6)
    future["lower"] = future["lower"].clip(lower=0)

    # Reference, not a model output: the seasonal-naive rule applied to the same
    # weeks. It is the strongest benchmark on the holdout, so it belongs next to
    # the forecast rather than hidden in the appendix.
    future["seasonal_naive_reference"] = [
        float(revenue.get(week - pd.Timedelta(weeks=SEASONAL_LAG), np.nan))
        for week in future["week_end"]
    ]
    future.to_csv(REPORTS_DIR / "forecast_future.csv", index=False)

    save_figure(plot_future_forecast(weekly, future), "23_forecast_future.png")

    # --- Persist --------------------------------------------------------------
    spec = FeatureSpec(feature_names=tuple(features))
    model_path = MODELS_DIR / MODEL_FILENAME
    spec_path = MODELS_DIR / SPEC_FILENAME
    joblib.dump(final_model, model_path)
    joblib.dump(spec, spec_path)

    weekly.to_csv(PROCESSED_DATA_DIR / "weekly_sales.csv", index=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "supervised regression on engineered time features (not ARIMA/ETS)",
        "granularity": "weekly (weeks ending Sunday, complete weeks only)",
        "granularity_evidence": granularity,
        "target": TARGET,
        "features": features,
        "feature_lags": sorted({int(name.split("_")[1]) for name in features if name.startswith("lag_")}),
        "split": {
            "train_weeks": int(len(train)),
            "test_weeks": int(len(test)),
            "train_start": str(train.index.min().date()),
            "train_end": str(train.index.max().date()),
            "test_start": str(test.index.min().date()),
            "test_end": str(test.index.max().date()),
            "shuffled": False,
        },
        "models": {
            "linear_regression": {"features": len(features), "scaling": "StandardScaler"},
            "random_forest": {
                "best_params": {key: value for key, value in search.best_params_.items()},
                "cv_splits": 4,
                "cv_rmse": cv_rmse,
            },
        },
        "selected_model": selected_name,
        "metrics": results,
        "selected_test_residual_interval": {"lower": interval[0], "upper": interval[1]},
        "forecast": {
            "horizon_weeks": HORIZON_WEEKS,
            "method": "recursive one-week-ahead predictions",
            "start": str(future["week_end"].min().date()),
            "end": str(future["week_end"].max().date()),
            "refit_on_all_labelled_weeks": True,
        },
        "random_state": RANDOM_STATE,
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    metadata_path = MODELS_DIR / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")

    from src.forecasting.report import build_report

    report_path = REPORTS_DIR / "forecasting_report.md"
    report_path.write_text(
        build_report(
            weekly=weekly,
            granularity=granularity,
            train=train,
            test=test,
            results=results,
            metrics_frame=metrics_frame,
            future=future,
            selected_name=selected_name,
            cv_rmse=cv_rmse,
            best_params=search.best_params_,
            interval=interval,
        ),
        encoding="utf-8",
    )

    print("\nFuture forecast:")
    print(
        future[["week_end", "forecast_revenue", "lower", "upper"]].to_string(
            index=False, float_format=lambda value: f"{value:,.0f}"
        )
    )
    print(f"\nSaved model  -> {model_path}")
    print(f"Saved spec   -> {spec_path}")
    print(f"Metadata     -> {metadata_path}")
    print(f"Report       -> {report_path}")

    return {
        "weekly": weekly,
        "train": train,
        "test": test,
        "results": results,
        "future": future,
        "selected": selected_name,
    }


def main() -> None:
    run()


if __name__ == "__main__":
    main()
