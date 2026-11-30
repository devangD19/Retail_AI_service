"""Metrics and cross-validation for the churn classifiers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.churn.config import DECISION_THRESHOLD
from src.config import RANDOM_STATE

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def evaluate_classifier(model, X, y, threshold: float = DECISION_THRESHOLD) -> dict[str, object]:
    """Score a fitted pipeline on held-out data at a fixed threshold.

    Because the classes are not evenly split, accuracy alone is not enough;
    precision, recall, F1 and ROC-AUC are reported together, and the confusion
    matrix shows the actual error counts.
    """
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "n_test": int(len(y)),
    }


def cross_validate_model(model, X, y, folds: int = 5) -> dict[str, dict[str, float]]:
    """Stratified k-fold scores on the training split (mean and standard deviation)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=1)
    return {
        metric: {
            "mean": float(np.mean(scores[f"test_{metric}"])),
            "std": float(np.std(scores[f"test_{metric}"])),
        }
        for metric in SCORING
    }


def metrics_table(results: dict[str, dict[str, object]]) -> pd.DataFrame:
    """One row per model, the metrics that matter for an imbalanced target."""
    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
            }
        )
    return pd.DataFrame(rows).set_index("model").round(4)


def select_better_model(results: dict[str, dict[str, object]]) -> str:
    """Pick the model with the higher F1, breaking ties on ROC-AUC.

    F1 is the primary criterion because it balances missed churners (costly:
    lost revenue) against false alarms (costly: wasted retention offers), and
    it is not inflated by the majority class the way accuracy is.
    """
    return max(results, key=lambda name: (results[name]["f1"], results[name]["roc_auc"]))
