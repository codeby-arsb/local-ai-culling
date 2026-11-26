import logging
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)


def generate_profiling_report(records: List[ImageRecord], output_dir: Path):
    """
    Generates dataset statistics, histograms, correlation matrices,
    and v2 profile CSVs from a list of completed ImageRecords.
    """
    logger.info("Generating Profiling Report...")

    profiling_dir = output_dir / "profiling"
    profiling_dir.mkdir(parents=True, exist_ok=True)

    data = []
    for r in records:
        data.append(
            {
                "filename": r.filename,
                "crop_sharpness": r.crop_sharpness,
                "tile_p90_sharpness": r.tile_p90_sharpness,
                "mean_brightness": r.mean_brightness,
                "face_count": r.face_count,
                "has_face": r.has_face,
                "face_confidence": r.face_confidence,
                "smile_mean": r.smile_mean,
                "blink_max": r.blink_max,
                "blink_left": r.blink_left,
                "blink_right": r.blink_right,
                "jaw_open_mean": r.jaw_open_mean,
                "eye_squint_mean": r.eye_squint_mean,
                "gaze_offset_mean": r.gaze_offset_mean,
                "brow_raise_mean": r.brow_raise_mean,
                "eye_state": r.eye_state,
                "eye_state_score": r.eye_state_score,
                "expression_score": r.expression_score,
                "expression_type": r.expression_type,
                "expression_confidence": r.expression_confidence,
                "face_visibility_score": r.face_visibility_score,
                "face_quality_score": r.face_quality_score,
                "number_of_faces": r.number_of_faces,
                "primary_face_index": r.primary_face_index,
                "largest_face_ratio": r.largest_face_ratio,
                "iso": r.exif.iso if r.exif else None,
                "editability_score": r.editability_score,
                "editability_confidence": r.editability_confidence,
                "shadow_recovery_score": r.shadow_recovery_score,
                "highlight_recovery_score": r.highlight_recovery_score,
                "recovery_noise": r.recovery_noise,
                "recovery_failure_reason": r.recovery_failure_reason,
                "duplicate_group_id": r.duplicate_group_id,
                "burst_size": r.burst_size,
                "similarity_score": r.similarity_score,
                "perceptual_hash": r.perceptual_hash,
                "classification": r.classification,
                "classification_reasons": " | ".join(r.classification_reasons)
                if r.classification_reasons
                else "",
                "processing_time_ms": r.processing_time_ms,
            }
        )

    df = pd.DataFrame(data)

    # 1. Manual Review Profile CSV (contains all v2 per-photo rules & face features)
    csv_path = profiling_dir / "manual_review.csv"
    csv_columns = [
        "filename",
        "crop_sharpness",
        "tile_p90_sharpness",
        "mean_brightness",
        "face_count",
        "has_face",
        "smile_mean",
        "blink_max",
        "blink_left",
        "blink_right",
        "jaw_open_mean",
        "eye_squint_mean",
        "gaze_offset_mean",
        "brow_raise_mean",
        "eye_state",
        "duplicate_group_id",
        "burst_size",
        "similarity_score",
        "perceptual_hash",
        "classification",
        "classification_reasons",
        "processing_time_ms",
    ]
    df[csv_columns].to_csv(csv_path, index=False)
    logger.info(f"Saved manual review CSV to {csv_path}")

    # 2. Duplicate Groups CSV
    duplicate_groups_path = output_dir / "duplicate_groups.csv"
    df[
        [
            "filename",
            "duplicate_group_id",
            "burst_size",
            "perceptual_hash",
            "similarity_score",
        ]
    ].to_csv(duplicate_groups_path, index=False)
    logger.info(f"Saved duplicate groups to {duplicate_groups_path}")

    # 3. Classification CSV (and backward-compatible manual_validation.csv)
    classification_cols = [
        "filename",
        "classification",
        "classification_reasons",
        "crop_sharpness",
        "tile_p90_sharpness",
        "mean_brightness",
        "face_count",
        "has_face",
        "smile_mean",
        "blink_max",
        "blink_left",
        "blink_right",
        "jaw_open_mean",
        "eye_squint_mean",
        "gaze_offset_mean",
        "brow_raise_mean",
        "eye_state",
        "eye_state_score",
        "expression_score",
        "expression_type",
        "expression_confidence",
        "face_visibility_score",
        "face_quality_score",
        "number_of_faces",
        "primary_face_index",
        "largest_face_ratio",
        "editability_score",
        "editability_confidence",
        "shadow_recovery_score",
        "highlight_recovery_score",
        "recovery_noise",
        "recovery_failure_reason",
        "duplicate_group_id",
        "burst_size",
        "processing_time_ms",
    ]

    def save_classification_csv(filename: str):
        path = output_dir / filename
        df[classification_cols].to_csv(path, index=False)
        logger.info(f"Saved classification output to {path}")

    save_classification_csv("classification.csv")
    save_classification_csv("manual_validation.csv")

    # 4. Statistical Summary
    stats_path = profiling_dir / "statistical_summary.csv"
    if not df.empty:
        df.describe().to_csv(stats_path)
        logger.info(f"Saved statistical summary to {stats_path}")

    # 5. Histograms
    metrics_to_plot = [
        "crop_sharpness",
        "mean_brightness",
        "face_count",
        "smile_mean",
        "blink_max",
    ]
    for metric in metrics_to_plot:
        if metric in df.columns and not df[metric].isna().all():
            plt.figure(figsize=(10, 6))
            sns.histplot(df[metric].dropna(), kde=True, bins=30)
            plt.title(f"Distribution of {metric}")
            plt.xlabel(metric)
            plt.ylabel("Frequency")
            plot_path = profiling_dir / f"hist_{metric}.png"
            plt.savefig(plot_path)
            plt.close()

    # 6. Correlation Matrix
    numeric_df = df.select_dtypes(include=["float64", "int64"])
    if numeric_df.shape[1] >= 2:
        plt.figure(figsize=(12, 10))
        corr = numeric_df.corr()
        sns.heatmap(corr, annot=False, cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Metric Correlation Heatmap")
        plt.tight_layout()
        corr_path = profiling_dir / "correlation_heatmap.png"
        plt.savefig(corr_path)
        plt.close()
        corr.to_csv(profiling_dir / "correlation_matrix.csv")

    logger.info(f"Saved histograms and correlation matrix to {profiling_dir}")
