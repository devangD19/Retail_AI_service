"""Reusable churn scoring: load the saved pipeline and score new customers.

The saved artifact is the complete scikit-learn pipeline (preprocessing +
classifier), so inference applies exactly the imputation, log transform,
scaling and one-hot encoding that were fitted during training.

Example::

    from src.churn.predict import ChurnPredictor

    predictor = ChurnPredictor.load()
    predictor.predict_one(
        {
            "recency_days": 120,
            "customer_age_days": 500,
            "frequency": 3,
            "monetary": 1800.0,
            "total_units": 240,
            "n_distinct_products": 18,
            "avg_order_value": 600.0,
            "avg_days_between_orders": 180.0,
            "orders_last_90d": 0,
            "monetary_last_90d": 0.0,
            "country": "United Kingdom",
        }
    )
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.churn.config import FEATURE_COLUMNS, RISK_BANDS
from src.churn.preprocessing import split_dataset
from src.config import MODELS_DIR

DEFAULT_MODEL = "churn_model.joblib"
DEFAULT_METADATA = "churn_model_metadata.json"


class ChurnPredictor:
    """Wrap the saved pipeline with validation, risk bands and metadata."""

    def __init__(self, pipeline, metadata: dict):
        self.pipeline = pipeline
        self.metadata = metadata
        self.threshold = float(metadata.get("decision_threshold", 0.5))
        self.feature_columns: list[str] = metadata["features"]["all"]

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "ChurnPredictor":
        model_path = models_dir / DEFAULT_MODEL
        metadata_path = models_dir / DEFAULT_METADATA
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run `python -m src.churn.train` first."
            )
        pipeline = joblib.load(model_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return cls(pipeline, metadata)

    @staticmethod
    def risk_band(probability: float) -> str:
        for upper, band in RISK_BANDS:
            if probability < upper:
                return band
        return "high"

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.feature_columns if column not in frame.columns]
        if missing:
            raise KeyError(
                "Input is missing required feature columns: " + ", ".join(missing)
            )
        prepared = frame.loc[:, self.feature_columns].copy()
        prepared["country"] = prepared["country"].astype(object).fillna("Unknown")
        return prepared

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score a table of customers; returns one row per input row."""
        prepared = self._prepare(frame)
        probabilities = self.pipeline.predict_proba(prepared)[:, 1]

        output = pd.DataFrame(index=frame.index)
        if "customer_id" in frame.columns:
            output["customer_id"] = frame["customer_id"].to_numpy()
        output["churn_probability"] = probabilities.round(4)
        output["churn_prediction"] = (probabilities >= self.threshold).astype(int)
        output["risk_band"] = [self.risk_band(value) for value in probabilities]
        return output

    def predict_one(self, record: dict) -> dict:
        """Score a single customer given as a dictionary of feature values."""
        row = self.predict_frame(pd.DataFrame([record])).iloc[0].to_dict()
        row["churn_probability"] = float(row["churn_probability"])
        row["churn_prediction"] = int(row["churn_prediction"])
        return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out churn customers.")
    parser.add_argument("--top", type=int, default=10, help="rows to print")
    args = parser.parse_args()

    from src.churn.dataset import load_churn_dataset

    predictor = ChurnPredictor.load()
    frame = load_churn_dataset().frame
    _, X_test, _, y_test = split_dataset(frame)

    scored = predictor.predict_frame(X_test).reset_index(drop=True)
    scored["actual_churned"] = y_test.reset_index(drop=True)
    top = scored.sort_values("churn_probability", ascending=False).head(args.top)

    print(f"Model: {predictor.metadata['selected_model_label']} "
          f"(threshold {predictor.threshold:.2f})")
    print(f"Scored {len(scored):,} held-out customers")
    print(top.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
