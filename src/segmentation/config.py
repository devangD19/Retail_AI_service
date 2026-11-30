"""Configuration for the customer segmentation module.

RFM clustering is unsupervised: there is no ground-truth segment to score
against. The settings here fix the feature definition, the outlier treatment,
the range of cluster counts tested and the rule used to choose one.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
ID_COLUMN: str = "customer_id"
RFM_FEATURES: list[str] = ["recency_days", "frequency", "monetary"]

SKEWED_FEATURES: list[str] = ["frequency", "monetary"]
"""Heavy-tailed RFM features: log1p before scaling (see the EDA figures)."""

CLIP_LOWER: float = 0.005
CLIP_UPPER: float = 0.995
"""Winsorising quantiles applied after the log transform.

Wholesale orders reach tens of thousands of units; without clipping, a handful
of accounts would define cluster centroids on their own. Only the extreme tails
are touched, and the number of clipped values is reported.
"""

# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------
K_MIN: int = 2
K_MAX: int = 10
ELBOW_MIN_K: int = 3
"""The elbow is searched from 3: k=2 only separates "recent" from "inactive"."""

MIN_SEGMENTS: int = 4
"""Smallest segmentation considered.

The business needs distinct groups for loyal, regular, occasional and at-risk
customers; k=2 and k=3 collapse those into one another, so they are excluded
even when their silhouette is higher.
"""

N_INIT: int = 25
MIN_CLUSTER_SHARE: float = 0.05
"""A cluster smaller than 5% of customers is not actionable for a small team."""

SILHOUETTE_TOLERANCE: float = 0.01
"""Larger k is rejected once its silhouette falls this far below the best."""

# ---------------------------------------------------------------------------
# Interpretation thresholds
# ---------------------------------------------------------------------------
# Cluster names are assigned by rules against percentiles of the whole customer
# base (see profiling.name_clusters), never by cluster id.
RECENCY_ACTIVE_QUANTILE: float = 0.50
RECENCY_COLD_QUANTILE: float = 0.75
FREQUENCY_HIGH_QUANTILE: float = 0.90
MONETARY_HIGH_QUANTILE: float = 0.75
