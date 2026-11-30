"""Figures for the churn module.

Each figure answers one question: how the label behaves across recency, how the
models rank customers (ROC), where each model's errors sit, which metric
favours which model, and which features drive the predictions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

from src.churn.config import TARGET
from src.churn.dataset import churn_rate_by_recency
from src.preprocessing.eda import ACCENT, save_figure, setup_style

MODEL_COLORS = {"Logistic Regression": "#2a6f97", "Random Forest": "#3d8b8b"}


def plot_churn_label(frame: pd.DataFrame) -> plt.Figure:
    """Churn rate by recency at the cutoff: does the label behave sensibly?"""
    table = churn_rate_by_recency(frame)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    sns.barplot(
        data=table,
        x="recency_days",
        y="churn_rate",
        ax=axes[0],
        color="#9ecae1",
        edgecolor="white",
    )
    axes[0].axhline(frame[TARGET].mean(), color="#8b1a1a", linestyle="--", linewidth=1)
    axes[0].annotate(
        f"overall churn rate {frame[TARGET].mean():.1%}",
        xy=(0.02, 0.92),
        xycoords="axes fraction",
        fontsize=9,
        color="#8b1a1a",
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xlabel("Days since last order at the cutoff")
    axes[0].set_ylabel("Share of customers churned")
    axes[0].set_title("Churn rate rises with recency, as expected")
    for patch, share, count in zip(axes[0].patches, table["churn_rate"], table["customers"]):
        axes[0].annotate(
            f"{share:.0%}\nn={count:,}",
            xy=(patch.get_x() + patch.get_width() / 2, share),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )

    counts = frame[TARGET].value_counts().sort_index()
    axes[1].bar(
        ["Retained (0)", "Churned (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#9ecae1", "#2a6f97"],
        edgecolor="white",
    )
    for index, value in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        axes[1].annotate(
            f"{value:,}\n({value / len(frame):.1%})",
            xy=(index, value),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[1].set_ylabel("Customers")
    axes[1].set_title("Class balance of the derived label")
    axes[1].set_ylim(0, counts.max() * 1.2)
    figure.tight_layout()
    return figure


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> plt.Figure:
    """ROC curves for every model, with the no-skill diagonal for reference."""
    figure, axis = plt.subplots(figsize=(6.4, 5.2))
    for name, (fpr, tpr, auc) in curves.items():
        axis.plot(
            fpr,
            tpr,
            linewidth=2,
            color=MODEL_COLORS.get(name),
            label=f"{name} (AUC = {auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="grey", label="No skill (AUC = 0.500)")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curves on the held-out test set")
    axis.legend(frameon=False, loc="lower right", fontsize=8.5)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    return figure


def plot_confusion_matrices(models: dict[str, object], X_test, y_test) -> plt.Figure:
    """Confusion matrices side by side, with counts and row percentages."""
    figure, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.4))
    axes = np.atleast_1d(axes)
    labels = ["Retained", "Churned"]

    # One colour scale for every panel, so shading is comparable across models.
    matrices = {
        name: confusion_matrix(np.asarray(y_test), model.predict(X_test), labels=[0, 1])
        for name, model in models.items()
    }
    vmax = max(matrix.max() for matrix in matrices.values())

    for axis, (name, matrix) in zip(axes, matrices.items()):
        row_share = matrix / matrix.sum(axis=1, keepdims=True)
        sns.heatmap(
            matrix,
            annot=np.array(
                [[f"{matrix[i, j]:,}\n{row_share[i, j]:.0%}" for j in range(2)] for i in range(2)]
            ),
            fmt="",
            cmap="crest",
            cbar=False,
            vmin=0,
            vmax=vmax,
            linewidths=1,
            linecolor="white",
            ax=axis,
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={"size": 11},
        )
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(f"{name}\n({matrix.sum():,} test customers)")
    figure.suptitle("Confusion matrices at the 0.5 threshold (test set)", y=1.02)
    figure.tight_layout()
    return figure


def plot_metric_comparison(results: dict[str, dict[str, object]]) -> plt.Figure:
    """Which model wins on which metric; accuracy alone is not the decision."""
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    frame = pd.DataFrame(
        {name: [metrics_values[m] for m in metrics] for name, metrics_values in results.items()},
        index=labels,
    ).reset_index(names="metric")

    long = frame.melt(id_vars="metric", var_name="model", value_name="score")
    figure, axis = plt.subplots(figsize=(9.5, 4.4))
    sns.barplot(data=long, x="metric", y="score", hue="model", ax=axis, palette="crest")
    axis.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    axis.annotate("chance level", xy=(0.02, 0.52), fontsize=8, color="grey")
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("")
    axis.set_ylabel("Score (0-1, higher is better)")
    axis.set_title("Test-set metrics at the 0.5 threshold")
    axis.legend(frameon=False, ncol=2, loc="upper right")
    return figure


def plot_feature_effects(
    random_forest,
    logistic_regression,
    feature_names: list[str],
    top_n: int = 12,
) -> plt.Figure:
    """Random Forest importances and Logistic Regression coefficients."""
    importances = pd.Series(
        random_forest.named_steps["model"].feature_importances_, index=feature_names
    ).sort_values(ascending=False).head(top_n)

    coefficients = pd.Series(
        logistic_regression.named_steps["model"].coef_[0], index=feature_names
    )
    strongest = coefficients.reindex(coefficients.abs().sort_values(ascending=False).index).head(top_n)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].barh(importances.index[::-1], importances.values[::-1], color="#3d8b8b")
    axes[0].set_title("Random Forest: feature importance")
    axes[0].set_xlabel("Mean decrease in impurity (share)")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="y", labelsize=8)

    colors = ["#8b1a1a" if value > 0 else "#2a6f97" for value in strongest.values[::-1]]
    axes[1].barh(strongest.index[::-1], strongest.values[::-1], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Logistic Regression: standardised coefficients")
    axes[1].set_xlabel("Effect on churn log-odds (red = more churn, blue = less)")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    return figure


__all__ = [
    "plot_churn_label",
    "plot_confusion_matrices",
    "plot_feature_effects",
    "plot_metric_comparison",
    "plot_roc_curves",
    "save_figure",
    "setup_style",
]
