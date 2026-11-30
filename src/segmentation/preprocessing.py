"""Scaling and outlier handling for the RFM features.

The three raw features are on wildly different scales (days, order counts, and
pounds with a 580,987 maximum), so K-Means - which minimises Euclidean distance -
would otherwise be driven entirely by spend. The transformer:

1. takes ``recency_days`` as-is,
2. applies ``log1p`` to frequency and monetary value (both heavily right-skewed),
3. winsorises the log values at the 0.5th/99.5th percentile,
4. standardises every column to mean 0 and standard deviation 1.

Step 3 is the "clean extreme values" step: genuine wholesale accounts are kept,
but their influence on the centroids is bounded. The number of clipped values is
recorded so the effect is visible rather than silent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.segmentation.config import CLIP_LOWER, CLIP_UPPER, SKEWED_FEATURES


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to quantile bounds learned on the training data."""

    def __init__(self, lower: float = CLIP_LOWER, upper: float = CLIP_UPPER):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.quantile(values, self.lower, axis=0)
        self.upper_bounds_ = np.quantile(values, self.upper, axis=0)
        self.n_features_in_ = values.shape[1]

        # Reported by the training script: how many values the clip touches.
        self.n_clipped_ = int(
            np.sum(values < self.lower_bounds_) + np.sum(values > self.upper_bounds_)
        )
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def build_rfm_transformer(recency_column: str = "recency_days") -> ColumnTransformer:
    """Recency standardised; frequency and monetary log-transformed then scaled."""
    return ColumnTransformer(
        transformers=[
            ("recency", StandardScaler(), [recency_column]),
            (
                "skewed",
                Pipeline(
                    steps=[
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("winsorise", Winsorizer()),
                        ("scale", StandardScaler()),
                    ]
                ),
                SKEWED_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def readable_feature_names(transformer: ColumnTransformer) -> list[str]:
    """Turn ``skewed__log1p__monetary`` style names into ``monetary``."""
    names = []
    for name in transformer.get_feature_names_out():
        for prefix in ("recency__", "skewed__log1p__", "skewed__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        names.append(name)
    return names


def transform_rfm(transformer: ColumnTransformer, frame: pd.DataFrame) -> np.ndarray:
    """Apply a fitted transformer to an RFM frame and return a dense array."""
    return np.asarray(transformer.transform(frame), dtype=float)


def clipped_value_count(transformer: ColumnTransformer) -> int:
    """Number of winsorised cells, read from the fitted pipeline."""
    winsorizer = transformer.named_transformers_["skewed"].named_steps["winsorise"]
    return int(winsorizer.n_clipped_)
