"""Reusable segmentation: assign a saved cluster to new customers.

Two entry points:

``CustomerSegmenter.predict_frame`` takes a table that already has the three RFM
columns. ``segment_customers`` starts from raw transaction lines, builds the RFM
features with the same function the preprocessing phase uses, and returns the
segment - which is what a dashboard or a batch job would call.

Example::

    from src.segmentation.predict import CustomerSegmenter

    segmenter = CustomerSegmenter.load()
    segmenter.predict_one({"recency_days": 45, "frequency": 8, "monetary": 2400.0})
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.preprocessing.features import build_customer_features
from src.segmentation.config import RFM_FEATURES
from src.segmentation.dataset import build_rfm_matrix

DEFAULT_PIPELINE = "segmentation_pipeline.joblib"
DEFAULT_METADATA = "segmentation_metadata.json"


class CustomerSegmenter:
    """Load the saved scaler + K-Means pipeline and score customers."""

    def __init__(self, pipeline, metadata: dict):
        self.pipeline = pipeline
        self.metadata = metadata
        self.segment_names: dict[int, str] = {
            int(item["cluster"]): item["segment"] for item in metadata["segments"]
        }

    @classmethod
    def load(cls, models_dir: Path = MODELS_DIR) -> "CustomerSegmenter":
        pipeline_path = models_dir / DEFAULT_PIPELINE
        metadata_path = models_dir / DEFAULT_METADATA
        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"{pipeline_path} not found. Run `python -m src.segmentation.train` first."
            )
        return cls(
            joblib.load(pipeline_path),
            json.loads(metadata_path.read_text(encoding="utf-8")),
        )

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in RFM_FEATURES if column not in frame.columns]
        if missing:
            raise KeyError(
                "Input is missing RFM columns: " + ", ".join(missing) + ". "
                "Use segment_customers() to build them from transactions."
            )
        return frame.loc[:, RFM_FEATURES].astype("float64")

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return cluster id and business segment for every input row."""
        clusters = self.pipeline.predict(self._prepare(frame))

        output = pd.DataFrame(index=frame.index)
        if "customer_id" in frame.columns:
            output["customer_id"] = frame["customer_id"].to_numpy()
        output["cluster"] = clusters.astype(int)
        output["segment"] = [self.segment_names.get(int(c), f"Cluster {int(c)}") for c in clusters]
        return output

    def predict_one(self, record: dict) -> dict:
        """Score a single customer given as a dict with the three RFM values."""
        row = self.predict_frame(pd.DataFrame([record])).iloc[0]
        return {"cluster": int(row["cluster"]), "segment": str(row["segment"])}


def build_rfm_from_transactions(
    transactions: pd.DataFrame,
    customer_id: int | None = None,
    reference_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Aggregate raw transaction lines into RFM features for one or all customers."""
    required = {"customer_id", "invoice", "invoice_datetime", "revenue", "quantity", "stock_code", "country"}
    missing = required - set(transactions.columns)
    if missing:
        raise KeyError(f"Transactions are missing columns: {sorted(missing)}")

    data = transactions.copy()
    if customer_id is not None:
        data = data[data["customer_id"] == customer_id]
        if data.empty:
            raise ValueError(f"No transactions found for customer_id={customer_id}")
    data["invoice_datetime"] = pd.to_datetime(data["invoice_datetime"])

    reference = pd.Timestamp(reference_date) if reference_date is not None else data["invoice_datetime"].max()
    features = build_customer_features(data, reference_date=reference)
    return features[["customer_id", *RFM_FEATURES]]


def segment_customers(
    transactions: pd.DataFrame,
    customer_id: int | None = None,
    reference_date: pd.Timestamp | str | None = None,
    segmenter: CustomerSegmenter | None = None,
) -> pd.DataFrame:
    """Return RFM values plus the assigned segment for the given transactions.

    ``reference_date`` fixes the recency anchor. Leaving it as ``None`` uses the
    last timestamp in the supplied data, which keeps a batch job reproducible on
    historical extracts but means the score depends on where the extract ends.
    """
    segmenter = segmenter or CustomerSegmenter.load()
    rfm = build_rfm_from_transactions(transactions, customer_id, reference_date)
    scored = segmenter.predict_frame(rfm)
    return rfm.merge(scored, on="customer_id", how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment customers from their transactions.")
    parser.add_argument("--customers", type=int, default=5, help="how many customers to score")
    args = parser.parse_args()

    from src.data.loader import load_processed_dataset

    transactions = load_processed_dataset("transactions_clean.csv.gz")
    frame = load_processed_dataset("customer_rfm.csv")
    sample_ids = frame["customer_id"].head(args.customers).tolist()

    segmenter = CustomerSegmenter.load()
    result = segment_customers(
        transactions,
        customer_id=sample_ids[0] if len(sample_ids) == 1 else None,
        segmenter=segmenter,
    )
    if len(sample_ids) > 1:
        result = result[result["customer_id"].isin(sample_ids)]

    print(f"Model: k={segmenter.metadata['chosen_k']} | "
          f"silhouette {segmenter.metadata['silhouette']:.3f}")
    print(result.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    main()
