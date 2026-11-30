"""Train, compare and save the churn classifiers.

Usage (from the project root):

    python -m src.churn.train

Steps: load the cleaned transactions, build the labelled table, split it, tune
and fit a Logistic Regression and a Random Forest inside preprocessing
pipelines, evaluate both on the same held-out test customers, pick the better
model, and write the model, preprocessing artifacts, metrics, figures and the
Markdown report.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never open a window

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from src.churn.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    DECISION_THRESHOLD,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    SKEWED_FEATURES,
    TARGET,
)
from src.churn.dataset import ChurnDataset, churn_rate_by_recency, load_churn_dataset
from src.churn.evaluate import (
    cross_validate_model,
    evaluate_classifier,
    metrics_table,
    select_better_model,
)
from src.churn.plots import (
    plot_churn_label,
    plot_confusion_matrices,
    plot_feature_effects,
    plot_metric_comparison,
    plot_roc_curves,
)
from src.churn.preprocessing import build_pipeline, readable_feature_names, split_dataset
from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, ensure_directories
from src.preprocessing.eda import save_figure, setup_style

MODEL_FILENAME = "churn_model.joblib"
PREPROCESSOR_FILENAME = "churn_preprocessor.joblib"
METADATA_FILENAME = "churn_model_metadata.json"
METRICS_FILENAME = "churn_metrics.json"

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
}

PARAM_GRIDS = {
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 5],
    },
}


def candidate_models() -> dict[str, object]:
    """The two classifiers, both weighting the minority class when needed."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def tune_and_fit(pipeline, X_train, y_train, param_grid) -> GridSearchCV:
    """Small grid search with stratified folds; refit on F1."""
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring=["f1", "roc_auc", "precision", "recall"],
        refit="f1",
        cv=CV_FOLDS,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run() -> dict[str, object]:
    """Execute the whole churn workflow and return the summary used by the CLI."""
    ensure_directories()
    setup_style()

    dataset: ChurnDataset = load_churn_dataset()
    frame = dataset.frame
    summary = dataset.summary
    print(
        f"Churn dataset: {summary['n_customers']:,} customers, "
        f"{summary['n_churned']:,} churned ({summary['churn_rate']:.1%})"
    )
    print(
        f"  features: {summary['feature_window_start'][:10]} -> {summary['feature_window_end'][:10]}, "
        f"label window ends {summary['label_window_end'][:10]}"
    )

    save_figure(plot_churn_label(frame), "11_churn_label_definition.png")
    rate_by_recency = churn_rate_by_recency(frame)

    X_train, X_test, y_train, y_test = split_dataset(frame)
    print(f"Split: {len(X_train):,} train / {len(X_test):,} test customers")

    results: dict[str, dict[str, object]] = {}
    searches: dict[str, GridSearchCV] = {}
    cv_scores: dict[str, dict] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted: dict[str, object] = {}

    from sklearn.metrics import roc_curve

    for key, estimator in candidate_models().items():
        label = MODEL_LABELS[key]
        print(f"Training {label} ...")
        pipeline = build_pipeline(estimator)
        search = tune_and_fit(pipeline, X_train, y_train, PARAM_GRIDS[key])
        best = search.best_estimator_
        fitted[key] = best
        searches[key] = search

        cv_scores[key] = cross_validate_model(best, X_train, y_train, folds=CV_FOLDS)
        results[key] = evaluate_classifier(best, X_test, y_test, threshold=DECISION_THRESHOLD)

        probabilities = best.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        curves[label] = (fpr, tpr, results[key]["roc_auc"])

        print(
            f"  best params: {search.best_params_} | "
            f"test F1 {results[key]['f1']:.3f}, ROC-AUC {results[key]['roc_auc']:.3f}"
        )

    comparison = metrics_table(results)
    print("\nHeld-out test metrics:")
    print(comparison.to_string(float_format=lambda value: f"{value:.4f}"))

    better_key = select_better_model(results)
    better_label = MODEL_LABELS[better_key]
    print(f"\nSelected model: {better_label} (higher test F1)")

    save_figure(plot_roc_curves(curves), "12_churn_roc_curves.png")
    save_figure(
        plot_confusion_matrices(
            {MODEL_LABELS[key]: fitted[key] for key in fitted}, X_test, y_test
        ),
        "13_churn_confusion_matrices.png",
    )
    save_figure(
        plot_metric_comparison({MODEL_LABELS[key]: results[key] for key in results}),
        "14_churn_metric_comparison.png",
    )

    preprocessor = fitted[better_key].named_steps["preprocess"]
    feature_names = readable_feature_names(preprocessor)
    save_figure(
        plot_feature_effects(
            fitted["random_forest"], fitted["logistic_regression"], feature_names
        ),
        "15_churn_feature_effects.png",
    )

    # --- Persist the selected model, its preprocessing and its metadata -------
    model_path = MODELS_DIR / MODEL_FILENAME
    preprocessor_path = MODELS_DIR / PREPROCESSOR_FILENAME
    joblib.dump(fitted[better_key], model_path)
    joblib.dump(preprocessor, preprocessor_path)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": better_key,
        "selected_model_label": better_label,
        "selection_rule": "highest held-out F1, ROC-AUC as tie-break",
        "decision_threshold": DECISION_THRESHOLD,
        "target": TARGET,
        "label_definition": summary["definition"],
        "label_summary": {
            key: summary[key]
            for key in (
                "n_customers",
                "n_churned",
                "n_retained",
                "churn_rate",
                "feature_window_start",
                "feature_window_end",
                "label_window_start",
                "label_window_end",
            )
        },
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all": FEATURE_COLUMNS,
            "log1p_transformed": SKEWED_FEATURES,
        },
        "preprocessing": {
            "numeric": "median imputation -> log1p on skewed columns -> standardisation",
            "categorical": "most-frequent imputation -> one-hot (min_frequency=20, unknown ignored)",
            "fitted_on": "training split only",
        },
        "class_weight": "balanced",
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        "best_params": {key: searches[key].best_params_ for key in searches},
        "cv_mean_f1": {key: cv_scores[key]["f1"]["mean"] for key in cv_scores},
        "test_metrics": {key: results[key] for key in results},
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    metadata_path = MODELS_DIR / METADATA_FILENAME
    metadata_path.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")

    metrics_payload = {
        "generated_at_utc": metadata["created_at_utc"],
        "label_definition": summary["definition"],
        "class_balance": {
            "n_customers": summary["n_customers"],
            "n_churned": summary["n_churned"],
            "churn_rate": summary["churn_rate"],
            "majority_baseline_accuracy": max(summary["churn_rate"], 1 - summary["churn_rate"]),
        },
        "test_metrics": {MODEL_LABELS[key]: results[key] for key in results},
        "cv_scores": {MODEL_LABELS[key]: cv_scores[key] for key in cv_scores},
        "selected_model": better_label,
    }
    (REPORTS_DIR / METRICS_FILENAME).write_text(
        json.dumps(metrics_payload, indent=2, default=_json_default), encoding="utf-8"
    )

    from src.churn.report import build_report

    report = build_report(
        dataset=dataset,
        results=results,
        cv_scores=cv_scores,
        searches=searches,
        selected_key=better_key,
        rate_by_recency=rate_by_recency,
        model_path=model_path,
    )
    report_path = REPORTS_DIR / "churn_model_report.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nSaved model      -> {model_path}")
    print(f"Saved preprocessor -> {preprocessor_path}")
    print(f"Saved metadata   -> {metadata_path}")
    print(f"Saved report     -> {report_path}")

    return {
        "dataset": dataset,
        "results": results,
        "cv_scores": cv_scores,
        "searches": searches,
        "selected_key": better_key,
        "models": fitted,
        "X_test": X_test,
        "y_test": y_test,
    }


def main() -> None:
    run()


if __name__ == "__main__":
    main()
