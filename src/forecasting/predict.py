"""Reusable forecasting: load the saved model and produce future weekly revenue.

The saved artifact contains the fitted estimator; the feature specification
records which lag/rolling/calendar columns it expects. Forecasting is recursive:
each predicted week is fed back as history for the next one, so uncertainty
grows with the horizon.

Example::

    from src.forecasting.predict import SalesForecaster

    forecaster = SalesForecaster.load()
    forecaster.forecast(horizon=4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.data.loader import load_processed_dataset
from src.forecasting.config import HORIZON_WEEKS
from src.forecasting.forecast import FeatureSpec, recursive_forecast

MODEL_FILENAME = "forecasting_model.joblib"
SPEC_FILENAME = "forecasting_feature_spec.joblib"
METADATA_FILENAME = "forecasting_metadata.json"


class SalesForecaster:
    """Load the saved regressor and forecast future weekly revenue."""

    def __init__(self, model, spec: FeatureSpec, metadata: dict):
        self.model = model
        self.spec = spec
        self.metadata = metadata

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "SalesForecaster":
        model_path = models_dir / MODEL_FILENAME
        spec_path = models_dir / SPEC_FILENAME
        metadata_path = models_dir / METADATA_FILENAME
        if not model_path.exists() or not spec_path.exists():
            raise FileNotFoundError(
                f"Forecasting artifacts not found in {models_dir}. "
                "Run `python -m src.forecasting.train` first."
            )
        return cls(
            joblib.load(model_path),
            joblib.load(spec_path),
            json.loads(metadata_path.read_text(encoding="utf-8")),
        )

    def forecast(
        self,
        horizon: int = HORIZON_WEEKS,
        revenue: pd.Series | None = None,
        with_interval: bool = True,
    ) -> pd.DataFrame:
        """Forecast weekly revenue after the last observed week."""
        if revenue is None:
            weekly = load_processed_dataset("weekly_sales.csv")
            weekly["week_end"] = pd.to_datetime(weekly["week_end"])
            revenue = weekly.set_index("week_end")["revenue"].astype(float)

        interval = None
        if with_interval and "selected_test_residual_interval" in self.metadata:
            bounds = self.metadata["selected_test_residual_interval"]
            interval = (float(bounds["lower"]), float(bounds["upper"]))

        forecast = recursive_forecast(
            self.model,
            revenue=revenue,
            horizon=horizon,
            feature_names=self.spec.feature_names,
            interval=interval,
        )
        if interval is not None:
            forecast["lower"] = forecast["lower"].clip(lower=0)
        forecast["week_start"] = forecast["week_end"] - pd.Timedelta(days=6)
        return forecast


def forecast_sales(horizon: int = HORIZON_WEEKS) -> pd.DataFrame:
    """Convenience wrapper: load the saved forecaster and predict."""
    return SalesForecaster.load().forecast(horizon=horizon)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast weekly sales.")
    parser.add_argument("--horizon", type=int, default=HORIZON_WEEKS, help="weeks to forecast")
    args = parser.parse_args()

    forecaster = SalesForecaster.load()
    forecast = forecaster.forecast(horizon=args.horizon)

    print(
        f"Model: {forecaster.metadata['selected_model']}"
        f" - {forecaster.metadata['method']}"
    )
    print(
        forecast[["week_start", "week_end", "forecast_revenue", "lower", "upper"]].to_string(
            index=False, float_format=lambda value: f"{value:,.0f}"
        )
    )


if __name__ == "__main__":
    main()
