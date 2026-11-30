"""Preprocessing and train/test splitting for the churn models.

Every transformation is fitted on the training split only, inside a
scikit-learn ``Pipeline``, so imputation values, scalers and the one-hot
vocabulary never see the test customers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.churn.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SKEWED_FEATURES,
    TARGET,
    TEST_SIZE,
)
from src.config import RANDOM_STATE

PLAIN_NUMERIC_FEATURES: list[str] = [c for c in NUMERIC_FEATURES if c not in SKEWED_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """Median-impute, log1p the skewed columns, scale, and one-hot the country."""
    return ColumnTransformer(
        transformers=[
            (
                "skewed",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        (
                            "log1p",
                            FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                SKEWED_FEATURES,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                PLAIN_NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=20,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(model) -> Pipeline:
    """Full estimator: preprocessing + classifier, fitted on the training split."""
    return Pipeline(steps=[("preprocess", build_preprocessor()), ("model", model)])


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split on the churn label."""
    X = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = frame[TARGET]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def readable_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Turn ``skewed__log1p__monetary`` style names into ``monetary``."""
    prefixes = (
        "skewed__log1p__",
        "skewed__",
        "numeric__",
        "categorical__onehot__",
        "categorical__",
    )
    cleaned = []
    for name in preprocessor.get_feature_names_out():
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name.startswith("country_infrequent"):
            name = "country_other"
        cleaned.append(name)
    return cleaned
