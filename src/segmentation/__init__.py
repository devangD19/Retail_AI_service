"""Customer segmentation (RFM + K-Means, unsupervised).

The dataset has no segment labels, so quality is judged by separation and by
whether the cluster profiles are interpretable in business terms.

Modules
-------
config           RFM features, winsorising, k range, naming percentiles
dataset          customer table, RFM matrix, reference percentiles
preprocessing    log1p + winsorising + standardisation, saved with the model
model_selection  inertia/silhouette for every k, elbow detection, selection rule
profiling        cluster RFM statistics and rule-based segment names
plots            k selection, segment scatter, profile heatmap, value mix
train            end-to-end CLI: fit, name, save artifacts, write the report
report           renders outputs/reports/segmentation_report.md
predict          CustomerSegmenter and segment_customers()
"""

from src.segmentation.dataset import load_customer_rfm

__all__ = ["load_customer_rfm"]
