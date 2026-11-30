"""Choosing the number of clusters with the elbow method and silhouette score.

Silhouette on RFM data almost always peaks at k=2, because splitting customers
into "recent" and "inactive" is the strongest structure in the data. That is not
an actionable segmentation, so the rule used here is:

1. require at least ``MIN_SEGMENTS`` groups, because k=2 and k=3 merge the
   behavioural groups the business needs to act on separately;
2. locate the elbow of the inertia curve (largest distance from the chord, k>=3);
3. test the elbow's immediate neighbourhood (elbow-1 to elbow+1) and keep the k
   with the highest silhouette, requiring every cluster to hold at least
   ``MIN_CLUSTER_SHARE`` of customers.

The elbow sets the region of interest; the silhouette decides inside it; the
minimum segment count keeps the result actionable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import RANDOM_STATE
from src.segmentation.config import (
    ELBOW_MIN_K,
    MIN_CLUSTER_SHARE,
    MIN_SEGMENTS,
    N_INIT,
)


def fit_kmeans(X: np.ndarray, k: int, n_init: int = N_INIT, random_state: int = RANDOM_STATE) -> KMeans:
    """Fit one K-Means model with deterministic initialisation settings."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)


def evaluate_k_range(X: np.ndarray, k_values: range) -> pd.DataFrame:
    """Inertia and silhouette for every candidate k."""
    rows = []
    for k in k_values:
        model = fit_kmeans(X, k)
        labels = model.labels_
        counts = np.bincount(labels, minlength=k)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(X, labels)),
                "smallest_cluster": int(counts.min()),
                "smallest_share": float(counts.min() / len(labels)),
            }
        )
    return pd.DataFrame(rows)


def detect_elbow(table: pd.DataFrame, min_k: int = ELBOW_MIN_K) -> int:
    """k at the largest distance from the line joining the first and last points.

    This is the standard geometric "knee" test on the inertia curve, restricted
    to k >= ``min_k`` so a trivial two-way split cannot be selected.
    """
    candidates = table[table["k"] >= min_k]
    ks = candidates["k"].to_numpy(dtype=float)
    inertia = candidates["inertia"].to_numpy(dtype=float)

    x = (ks - ks.min()) / (ks.max() - ks.min())
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())

    # Perpendicular distance from the chord between the first and last points.
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    distance = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / np.hypot(y2 - y1, x2 - x1)
    return int(ks[int(np.argmax(distance))])


def select_k(table: pd.DataFrame) -> tuple[int, dict[str, object]]:
    """Apply the elbow + silhouette rule and return the chosen k with a reason."""
    elbow = detect_elbow(table)
    window_low = max(elbow - 1, MIN_SEGMENTS)
    window_high = elbow + 1

    window = table[(table["k"] >= window_low) & (table["k"] <= window_high)]
    eligible = window[window["smallest_share"] >= MIN_CLUSTER_SHARE]

    if eligible.empty:
        eligible = table[
            (table["k"] >= MIN_SEGMENTS) & (table["smallest_share"] >= MIN_CLUSTER_SHARE)
        ]
    if eligible.empty:
        raise ValueError(
            "No candidate k leaves every cluster above "
            f"{MIN_CLUSTER_SHARE:.0%} of customers; widen the k range."
        )

    # Highest silhouette wins; a tie prefers the smaller (simpler) k.
    ordered = eligible.sort_values(["silhouette", "k"], ascending=[False, True])
    chosen_row = ordered.iloc[0]
    chosen = int(chosen_row["k"])

    candidates = [
        {
            "k": int(row.k),
            "silhouette": float(row.silhouette),
            "smallest_share": float(row.smallest_share),
        }
        for row in window.itertuples()
    ]

    reason = {
        "elbow_k": elbow,
        "tested_k": [int(value) for value in table["k"]],
        "candidate_window": [int(window_low), int(window_high)],
        "candidates": candidates,
        "chosen_k": chosen,
        "chosen_silhouette": float(chosen_row["silhouette"]),
        "rule": (
            f"at least {MIN_SEGMENTS} segments; elbow of inertia (k>={ELBOW_MIN_K}); then the "
            f"highest silhouette in the elbow neighbourhood (k={window_low}-{window_high}) "
            f"with every cluster holding at least {MIN_CLUSTER_SHARE:.0%} of customers"
        ),
    }
    return chosen, reason
