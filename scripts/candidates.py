#!/usr/bin/env python3
"""
Candidate Scoring Models (Stage 3a)

Defines offline scoring and classification models (M0 through M4)
and comparative evaluation metrics for photography culling.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore


def compute_local_percentiles(
    values: np.ndarray, window_before: int = 20, window_after: int = 20
) -> np.ndarray:
    """
    Computes the percentile of each value within its local neighbourhood window.
    Window size is [max(0, i - window_before), min(N, i + window_after + 1)].
    Percentiles are in range [0.0, 100.0].
    """
    n = len(values)
    percentiles = np.zeros(n, dtype=float)

    for i in range(n):
        start = max(0, i - window_before)
        end = min(n, i + window_after + 1)
        local_window = values[start:end]
        percentiles[i] = float(percentileofscore(local_window, values[i], kind="weak"))

    return percentiles


def compute_whole_percentiles(values: np.ndarray) -> np.ndarray:
    """Computes the percentile of each value within the entire array [0.0, 100.0]."""
    n = len(values)
    percentiles = np.zeros(n, dtype=float)
    for i in range(n):
        percentiles[i] = float(percentileofscore(values, values[i], kind="weak"))
    return percentiles


def compute_hard_fails(
    df: pd.DataFrame, local_ss_pct: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    """
    Computes hard fail status for M2, M3, and M4:
      1. Raw subject sharpness is below the 5th percentile of local neighbourhood (< 5.0)
      2. Mean brightness < 12 or > 245
      3. Eye state is 'Both Eyes Closed' AND a face was detected
    """
    n = len(df)
    hard_fails = np.zeros(n, dtype=bool)
    reasons = ["" for _ in range(n)]

    mean_br = df.get("mean_brightness", df.get("average_brightness", pd.Series(100.0, index=df.index))).values
    eye_states = df.get("eye_state", pd.Series("", index=df.index)).fillna("").values
    face_counts = df.get("face_count", df.get("number_of_faces", pd.Series(0, index=df.index))).fillna(0).values

    for i in range(n):
        fail_sharp = bool(local_ss_pct[i] < 5.0)
        fail_bright = bool(mean_br[i] < 12.0 or mean_br[i] > 245.0)
        fail_eyes = bool(eye_states[i] == "Both Eyes Closed" and face_counts[i] > 0)

        if fail_sharp or fail_bright or fail_eyes:
            hard_fails[i] = True
            r_list = []
            if fail_sharp:
                r_list.append(f"Local Sharpness < 5% ({local_ss_pct[i]:.1f}%)")
            if fail_bright:
                r_list.append(f"Extreme Brightness ({mean_br[i]:.1f})")
            if fail_eyes:
                r_list.append("Both Eyes Closed with Face")
            reasons[i] = " | ".join(r_list)

    return hard_fails, reasons


def run_model_m0(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    M0 = current baseline behaviour.
    Exact reproduction of Phase 5B rule-based classification.
    """
    n = len(df)
    raw_ss = df["subject_sharpness"].values
    term_ss = df.get("term_ss", np.minimum(raw_ss, 150.0) * 0.3).values
    term_sv = df.get("term_sv", df.get("subject_visibility_score", pd.Series(0.0, index=df.index)) * 30.0).values
    term_fc = df.get("term_fc", df.get("face_confidence", pd.Series(0.0, index=df.index)) * 15.0).values
    term_fs = df.get("term_fs", np.minimum(df.get("face_sharpness", pd.Series(0.0, index=df.index)).fillna(0.0), 100.0) * 0.1).values

    pen_noise = df.get("penalty_noise", df.get("luminance_noise", pd.Series(0.0, index=df.index)) * 3.0).values
    pen_ue = df.get("penalty_ue", np.minimum(df.get("underexposure_score", pd.Series(0.0, index=df.index)), 50.0) * 0.2).values
    pen_expr = df.get("penalty_expr", pd.Series(0.0, index=df.index)).values

    if "penalty_edit" in df.columns:
        pen_edit = df["penalty_edit"].values
    else:
        edit_score = df.get("editability_score", pd.Series(85.0, index=df.index)).fillna(85.0).values
        deficit = np.maximum(0.0, 85.0 - edit_score)
        pen_edit = (deficit**1.2) * 0.15

    is_best = df.get("is_best_frame", pd.Series("Yes", index=df.index)).apply(
        lambda x: str(x).lower() in {"yes", "true", "1"}
    ).values

    scores = term_ss + term_sv + term_fc + term_fs - pen_noise - pen_ue - pen_expr - pen_edit
    scores = np.round(scores, 2)

    classes = []
    for i in range(n):
        s = scores[i]
        ss = raw_ss[i]
        if s < 40.0 or ss < 10.0:
            classes.append("REJECT")
        elif s >= 60.0 and ss > 30.0:
            classes.append("KEEP" if is_best[i] else "REVIEW")
        else:
            classes.append("REVIEW")

    return scores, classes


def run_model_m1(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    M1 = M0 score, but with underexposure penalty = 0 and editability penalty capped at 5.
    Same 40 and 60 thresholds.
    """
    n = len(df)
    raw_ss = df["subject_sharpness"].values
    term_ss = df.get("term_ss", np.minimum(raw_ss, 150.0) * 0.3).values
    term_sv = df.get("term_sv", df.get("subject_visibility_score", pd.Series(0.0, index=df.index)) * 30.0).values
    term_fc = df.get("term_fc", df.get("face_confidence", pd.Series(0.0, index=df.index)) * 15.0).values
    term_fs = df.get("term_fs", np.minimum(df.get("face_sharpness", pd.Series(0.0, index=df.index)).fillna(0.0), 100.0) * 0.1).values

    pen_noise = df.get("penalty_noise", df.get("luminance_noise", pd.Series(0.0, index=df.index)) * 3.0).values
    pen_expr = df.get("penalty_expr", pd.Series(0.0, index=df.index)).values

    if "penalty_edit" in df.columns:
        orig_edit = df["penalty_edit"].values
    else:
        edit_score = df.get("editability_score", pd.Series(85.0, index=df.index)).fillna(85.0).values
        deficit = np.maximum(0.0, 85.0 - edit_score)
        orig_edit = (deficit**1.2) * 0.15
    pen_edit = np.minimum(orig_edit, 5.0)

    is_best = df.get("is_best_frame", pd.Series("Yes", index=df.index)).apply(
        lambda x: str(x).lower() in {"yes", "true", "1"}
    ).values

    # Underexposure penalty removed (0.0)
    scores = term_ss + term_sv + term_fc + term_fs - pen_noise - 0.0 - pen_expr - pen_edit
    scores = np.round(scores, 2)

    classes = []
    for i in range(n):
        s = scores[i]
        ss = raw_ss[i]
        if s < 40.0 or ss < 10.0:
            classes.append("REJECT")
        elif s >= 60.0 and ss > 30.0:
            classes.append("KEEP" if is_best[i] else "REVIEW")
        else:
            classes.append("REVIEW")

    return scores, classes


def run_model_m2(
    df: pd.DataFrame, local_ss_pct: np.ndarray, hard_fails: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    """
    M2 = M1 score, but classification changes:
      - REJECT only if hard fail
      - KEEP = top 15% of photos by score within dataset AND not a hard fail
      - Everything else REVIEW
      - Sharpness term is old formula: min(raw_ss, 150) * 0.3
      - Non-best burst frames are NOT demoted
    """
    scores, _ = run_model_m1(df)
    n = len(df)

    # Top 15% threshold within the dataset
    score_thresh = float(np.percentile(scores, 85.0))

    classes = []
    for i in range(n):
        if hard_fails[i]:
            classes.append("REJECT")
        elif scores[i] >= score_thresh:
            classes.append("KEEP")
        else:
            classes.append("REVIEW")

    return scores, classes


def run_model_m3(
    df: pd.DataFrame,
    whole_ss_pct: np.ndarray,
    hard_fails: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """
    M3 = M2, but sharpness term becomes:
      0.45 * (percentile of photo's raw subject sharpness within WHOLE dataset, 0 to 100)
    """
    n = len(df)
    term_ss = 0.45 * whole_ss_pct

    term_sv = df.get("term_sv", df.get("subject_visibility_score", pd.Series(0.0, index=df.index)) * 30.0).values
    term_fc = df.get("term_fc", df.get("face_confidence", pd.Series(0.0, index=df.index)) * 15.0).values
    term_fs = df.get("term_fs", np.minimum(df.get("face_sharpness", pd.Series(0.0, index=df.index)).fillna(0.0), 100.0) * 0.1).values

    pen_noise = df.get("penalty_noise", df.get("luminance_noise", pd.Series(0.0, index=df.index)) * 3.0).values
    pen_expr = df.get("penalty_expr", pd.Series(0.0, index=df.index)).values

    if "penalty_edit" in df.columns:
        orig_edit = df["penalty_edit"].values
    else:
        edit_score = df.get("editability_score", pd.Series(85.0, index=df.index)).fillna(85.0).values
        deficit = np.maximum(0.0, 85.0 - edit_score)
        orig_edit = (deficit**1.2) * 0.15
    pen_edit = np.minimum(orig_edit, 5.0)

    scores = term_ss + term_sv + term_fc + term_fs - pen_noise - 0.0 - pen_expr - pen_edit
    scores = np.round(scores, 2)

    score_thresh = float(np.percentile(scores, 85.0))

    classes = []
    for i in range(n):
        if hard_fails[i]:
            classes.append("REJECT")
        elif scores[i] >= score_thresh:
            classes.append("KEEP")
        else:
            classes.append("REVIEW")

    return scores, classes


def run_model_m4(
    df: pd.DataFrame,
    local_ss_pct: np.ndarray,
    hard_fails: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    """
    M4 = M2, but sharpness term becomes:
      0.45 * (percentile of photo's raw subject sharpness within its LOCAL neighbourhood, 0 to 100)
    Also uses local-percentile for hard-fail sharpness rule (< 5.0).
    """
    n = len(df)
    term_ss = 0.45 * local_ss_pct

    term_sv = df.get("term_sv", df.get("subject_visibility_score", pd.Series(0.0, index=df.index)) * 30.0).values
    term_fc = df.get("term_fc", df.get("face_confidence", pd.Series(0.0, index=df.index)) * 15.0).values
    term_fs = df.get("term_fs", np.minimum(df.get("face_sharpness", pd.Series(0.0, index=df.index)).fillna(0.0), 100.0) * 0.1).values

    pen_noise = df.get("penalty_noise", df.get("luminance_noise", pd.Series(0.0, index=df.index)) * 3.0).values
    pen_expr = df.get("penalty_expr", pd.Series(0.0, index=df.index)).values

    if "penalty_edit" in df.columns:
        orig_edit = df["penalty_edit"].values
    else:
        edit_score = df.get("editability_score", pd.Series(85.0, index=df.index)).fillna(85.0).values
        deficit = np.maximum(0.0, 85.0 - edit_score)
        orig_edit = (deficit**1.2) * 0.15
    pen_edit = np.minimum(orig_edit, 5.0)

    scores = term_ss + term_sv + term_fc + term_fs - pen_noise - 0.0 - pen_expr - pen_edit
    scores = np.round(scores, 2)

    score_thresh = float(np.percentile(scores, 85.0))

    classes = []
    for i in range(n):
        if hard_fails[i]:
            classes.append("REJECT")
        elif scores[i] >= score_thresh:
            classes.append("KEEP")
        else:
            classes.append("REVIEW")

    return scores, classes


def evaluate_model_metrics(
    sub_df: pd.DataFrame, score_col: str, class_col: str
) -> Dict[str, Any]:
    """
    Computes all Stage 3a requested metrics on a dataset subset:
      - keeps in REJECT (count and percent of keeps)
      - size of the REJECT pile (count and percent of total)
      - KEEP pile size (count and percent of total)
      - KEEP precision (% of tool KEEP that are in photographer keeps)
      - REVIEW pile size (count and percent of total)
      - recall at top 30% (% of keeps in top 30% by score)
      - recall at top 20% (% of keeps in top 20% by score)
      - average percentile rank of keeps (0 = top, 100 = bottom)
      - burst pick agreement vs expected random pick agreement
    """
    n_total = len(sub_df)
    if n_total == 0:
        return {}

    is_keep = sub_df["in_my_keeps"].apply(lambda x: str(x).lower() in {"yes", "1", "true"}).values
    n_keeps = int(np.sum(is_keep))

    classes = sub_df[class_col].values
    scores = sub_df[score_col].values

    # 1. Keeps in REJECT
    k_in_rej = int(np.sum((classes == "REJECT") & is_keep))
    k_in_rej_pct = (k_in_rej / n_keeps * 100.0) if n_keeps > 0 else 0.0

    # 2. REJECT pile size
    tool_rej = int(np.sum(classes == "REJECT"))
    tool_rej_pct = (tool_rej / n_total * 100.0) if n_total > 0 else 0.0

    # 3. KEEP pile size & precision
    k_in_keep = int(np.sum((classes == "KEEP") & is_keep))
    tool_keep = int(np.sum(classes == "KEEP"))
    tool_keep_pct = (tool_keep / n_total * 100.0) if n_total > 0 else 0.0
    keep_precision = (k_in_keep / tool_keep * 100.0) if tool_keep > 0 else 0.0

    # 4. REVIEW pile size
    tool_rev = int(np.sum(classes == "REVIEW"))
    tool_rev_pct = (tool_rev / n_total * 100.0) if n_total > 0 else 0.0

    # 5. Ranking metrics
    # Stable sort descending by score
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n_total, dtype=float)
    ranks[order] = np.arange(n_total, dtype=float)
    pct_ranks = (ranks / (n_total - 1) * 100.0) if n_total > 1 else np.zeros(n_total)

    # Top 30% cutoff
    top30_k = int(round(0.30 * n_total))
    top30_mask = ranks < top30_k
    k_in_top30 = int(np.sum(top30_mask & is_keep))
    recall_top30 = (k_in_top30 / n_keeps * 100.0) if n_keeps > 0 else 0.0

    # Top 20% cutoff
    top20_k = int(round(0.20 * n_total))
    top20_mask = ranks < top20_k
    k_in_top20 = int(np.sum(top20_mask & is_keep))
    recall_top20 = (k_in_top20 / n_keeps * 100.0) if n_keeps > 0 else 0.0

    # Average percentile rank of keeps (0 = top, 100 = bottom)
    avg_pct_rank = float(np.mean(pct_ranks[is_keep])) if n_keeps > 0 else 0.0

    # 6. Burst pick agreement
    dup_col = "duplicate_group_id"
    burst_matches = 0
    expected_random_sum = 0.0
    burst_count_with_keeps = 0

    if dup_col in sub_df.columns:
        groups = sub_df.groupby(dup_col)
        for gid, b_df in groups:
            if not gid or len(b_df) <= 1:
                continue
            b_is_keep = b_df["in_my_keeps"].apply(lambda x: str(x).lower() in {"yes", "1", "true"}).values
            b_k_count = int(np.sum(b_is_keep))
            if b_k_count == 0:
                continue

            burst_count_with_keeps += 1
            # Random pick expected probability
            expected_random_sum += b_k_count / len(b_df)

            # Model pick: highest score in the burst
            best_idx = np.argmax(b_df[score_col].values)
            if b_is_keep[best_idx]:
                burst_matches += 1

    burst_agreement_pct = (burst_matches / burst_count_with_keeps * 100.0) if burst_count_with_keeps > 0 else 0.0
    burst_random_pct = (expected_random_sum / burst_count_with_keeps * 100.0) if burst_count_with_keeps > 0 else 0.0

    return {
        "n_total": n_total,
        "n_keeps": n_keeps,
        "keeps_in_rej": k_in_rej,
        "keeps_in_rej_pct": k_in_rej_pct,
        "tool_rej": tool_rej,
        "tool_rej_pct": tool_rej_pct,
        "tool_keep": tool_keep,
        "tool_keep_pct": tool_keep_pct,
        "k_in_keep": k_in_keep,
        "keep_precision": keep_precision,
        "tool_rev": tool_rev,
        "tool_rev_pct": tool_rev_pct,
        "k_in_top30": k_in_top30,
        "recall_top30": recall_top30,
        "k_in_top20": k_in_top20,
        "recall_top20": recall_top20,
        "avg_pct_rank": avg_pct_rank,
        "burst_matches": burst_matches,
        "burst_count_with_keeps": burst_count_with_keeps,
        "burst_agreement_pct": burst_agreement_pct,
        "expected_random_sum": expected_random_sum,
        "burst_random_pct": burst_random_pct,
    }
