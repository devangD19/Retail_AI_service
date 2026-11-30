"""Train the RFM K-Means segmentation and save everything it produces.

Usage (from the project root):

    python -m src.segmentation.train

Steps: load the customer table, build RFM, fit the scaling pipeline, score every
candidate k with inertia and silhouette, choose k with the documented rule, fit
the final K-Means, profile and name the clusters, then write the model, scaler,
labels, profiles, figures and report.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: save figures, never open a window

import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_directories,
)
from src.preprocessing.eda import save_figure, setup_style
from src.segmentation.config import K_MAX, K_MIN, N_INIT, SKEWED_FEATURES
from src.segmentation.dataset import (
    build_rfm_matrix,
    load_customer_rfm,
    reference_quantiles,
)
from src.segmentation.model_selection import evaluate_k_range, fit_kmeans, select_k
from src.segmentation.plots import (
    plot_k_selection,
    plot_profile_heatmap,
    plot_segment_scatter,
    plot_value_mix,
)
from src.segmentation.preprocessing import (
    build_rfm_transformer,
    clipped_value_count,
    transform_rfm,
)
from src.segmentation.profiling import (
    attach_segments,
    cluster_profiles,
    name_clusters,
    segment_summary,
)

KMEANS_FILENAME = "segmentation_kmeans.joblib"
SCALER_FILENAME = "segmentation_scaler.joblib"
PIPELINE_FILENAME = "segmentation_pipeline.joblib"
METADATA_FILENAME = "segmentation_metadata.json"
SEGMENTS_FILENAME = "customer_segments.csv"


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run() -> dict[str, object]:
    ensure_directories()
    setup_style()

    frame = load_customer_rfm()
    rfm = build_rfm_matrix(frame)
    print(f"Customers: {len(frame):,} with RFM features {list(rfm.columns)}")

    transformer = build_rfm_transformer().fit(rfm)
    scaled = transform_rfm(transformer, rfm)
    print(
        f"Scaled matrix: {scaled.shape[0]:,} x {scaled.shape[1]} "
        f"({clipped_value_count(transformer)} extreme values winsorised)"
    )

    table = evaluate_k_range(scaled, range(K_MIN, K_MAX + 1))
    print("\nCandidate cluster counts:")
    print(
        table.to_string(
            index=False,
            formatters={
                "inertia": "{:,.0f}".format,
                "silhouette": "{:.3f}".format,
                "smallest_share": "{:.1%}".format,
            },
        )
    )

    chosen_k, reason = select_k(table)
    print(
        f"\nChosen k={chosen_k} (elbow at k={reason['elbow_k']}, "
        f"silhouette {reason['chosen_silhouette']:.3f})"
    )

    kmeans = fit_kmeans(scaled, chosen_k)
    profiles = cluster_profiles(frame, kmeans.labels_)
    named = name_clusters(profiles, reference_quantiles(frame))
    summary = segment_summary(profiles, named)
    data = attach_segments(frame, kmeans.labels_, named)

    print("\nSegment profile:")
    print(
        summary[
            ["customers", "share", "recency_mean", "frequency_mean", "monetary_mean", "revenue_share"]
        ].to_string(
            formatters={
                "share": "{:.1%}".format,
                "revenue_share": "{:.1%}".format,
                "recency_mean": "{:.0f}".format,
                "frequency_mean": "{:.1f}".format,
                "monetary_mean": "{:,.0f}".format,
            }
        )
    )

    save_figure(
        plot_k_selection(table, chosen_k, int(reason["elbow_k"])),
        "16_segmentation_k_selection.png",
    )
    save_figure(plot_segment_scatter(data, summary), "17_customer_segments_scatter.png")
    save_figure(plot_profile_heatmap(summary), "18_segment_rfm_profile.png")
    save_figure(plot_value_mix(summary), "19_segment_customer_vs_revenue_share.png")

    # --- Persist the model, the scaler and the outputs ------------------------
    kmeans_path = MODELS_DIR / KMEANS_FILENAME
    scaler_path = MODELS_DIR / SCALER_FILENAME
    pipeline_path = MODELS_DIR / PIPELINE_FILENAME
    joblib.dump(kmeans, kmeans_path)
    joblib.dump(transformer, scaler_path)
    joblib.dump(Pipeline([("transformer", transformer), ("kmeans", kmeans)]), pipeline_path)

    segments_path = PROCESSED_DATA_DIR / SEGMENTS_FILENAME
    data[
        ["customer_id", "country", "recency_days", "frequency", "monetary", "cluster", "segment"]
    ].to_csv(segments_path, index=False)

    profiles_path = REPORTS_DIR / "segmentation_cluster_profiles.csv"
    summary.to_csv(profiles_path)

    winsorizer = transformer.named_transformers_["skewed"].named_steps["winsorise"]
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_date": str(frame["last_purchase"].max().date()),
        "n_customers": int(len(frame)),
        "features": list(rfm.columns),
        "chosen_k": int(chosen_k),
        "selection": reason,
        "k_table": table.to_dict(orient="records"),
        "silhouette": float(reason["chosen_silhouette"]),
        "inertia": float(table.loc[table["k"] == chosen_k, "inertia"].iloc[0]),
        "training": {
            "algorithm": "KMeans",
            "n_init": N_INIT,
            "random_state": RANDOM_STATE,
            "scaled_features": 3,
        },
        "preprocessing": {
            "recency": "standardised on the raw day count",
            "frequency_monetary": "log1p -> winsorise 0.5-99.5% -> standardise",
            "n_winsorised_values": clipped_value_count(transformer),
            "winsor_bounds_log": {
                name: {"lower": float(low), "upper": float(high)}
                for name, low, high in zip(
                    SKEWED_FEATURES, winsorizer.lower_bounds_, winsorizer.upper_bounds_
                )
            },
            "winsor_bounds_raw": {
                name: {"lower": float(np.expm1(low)), "upper": float(np.expm1(high))}
                for name, low, high in zip(
                    SKEWED_FEATURES, winsorizer.lower_bounds_, winsorizer.upper_bounds_
                )
            },
        },
        "reference_quantiles": reference_quantiles(frame),
        "segments": [
            {
                "cluster": int(cluster),
                "segment": str(row["segment"]),
                "rationale": str(row["rationale"]),
                "customers": int(row["customers"]),
                "share": float(row["share"]),
                "revenue_share": float(row["revenue_share"]),
                "recency_mean": float(row["recency_mean"]),
                "frequency_mean": float(row["frequency_mean"]),
                "monetary_mean": float(row["monetary_mean"]),
            }
            for cluster, row in summary.iterrows()
        ],
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    metadata_path = MODELS_DIR / METADATA_FILENAME
    metadata_path.write_text(
        json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8"
    )

    from src.segmentation.report import build_report

    report_path = REPORTS_DIR / "segmentation_report.md"
    report_path.write_text(
        build_report(
            frame=frame,
            table=table,
            reason=reason,
            summary=summary,
            n_winsorised=clipped_value_count(transformer),
            boundaries=metadata["preprocessing"]["winsor_bounds_raw"],
        ),
        encoding="utf-8",
    )

    print(f"\nSaved K-Means       -> {kmeans_path}")
    print(f"Saved scaler        -> {scaler_path}")
    print(f"Saved pipeline      -> {pipeline_path}")
    print(f"Saved metadata      -> {metadata_path}")
    print(f"Saved labels        -> {segments_path}")
    print(f"Saved report        -> {report_path}")

    return {
        "frame": frame,
        "data": data,
        "table": table,
        "reason": reason,
        "kmeans": kmeans,
        "transformer": transformer,
        "profiles": summary,
    }


def main() -> None:
    run()


if __name__ == "__main__":
    main()
