#!/usr/bin/env python3
"""
Evaluation Harness against Photographer Keeps (Stage 2b & Stage 3a)

Evaluates AI culling outputs against a photographer's curated keep selection folder.
Supports:
  - Multi-dataset evaluation (--dataset NAME:OUTPUT_DIR:KEEPS_DIR)
  - Candidate scoring models M0 to M4 offline evaluation
  - Chronological ordering by capture time or photo number
  - Burst-safe 70% boundary split for non-SAM datasets (SAM split at photo 165)
  - Detailed recall, precision, percentile ranking, and burst pick agreement metrics
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Support importing candidates module whether executed as script or imported as package
try:
    from scripts.candidates import (
        compute_hard_fails,
        compute_local_percentiles,
        compute_whole_percentiles,
        evaluate_model_metrics,
        run_model_m0,
        run_model_m1,
        run_model_m2,
        run_model_m3,
        run_model_m4,
        run_model_m5a,
        run_model_m5b,
        run_model_m5c,
    )
except ImportError:
    from candidates import (  # type: ignore
        compute_hard_fails,
        compute_local_percentiles,
        compute_whole_percentiles,
        evaluate_model_metrics,
        run_model_m0,
        run_model_m1,
        run_model_m2,
        run_model_m3,
        run_model_m4,
        run_model_m5a,
        run_model_m5b,
        run_model_m5c,
    )


def parse_overrides(override_args: Optional[List[str]]) -> Dict[str, float]:
    """
    Parses comma-separated or repeated key=value override arguments.
    Supports keys like:
      - underexposure_penalty, ue_penalty (or 0 to remove)
      - editability_penalty, edit_penalty (or 0 to remove)
      - cap_underexposure_penalty, cap_ue
      - cap_editability_penalty, cap_edit
      - keep_threshold, keep_thresh
      - reject_threshold, reject_thresh
    """
    overrides: Dict[str, float] = {}
    if not override_args:
        return overrides

    for item in override_args:
        pairs = item.split(",")
        for pair in pairs:
            if not pair.strip():
                continue
            if "=" not in pair:
                raise ValueError(f"Malformed override parameter (expected key=value): '{pair}'")
            k, v = pair.split("=", 1)
            k = k.strip().lower()
            try:
                val = float(v.strip())
            except ValueError:
                raise ValueError(f"Override value for '{k}' must be numeric, got '{v.strip()}'")

            # Canonicalize keys
            if k in {"underexposure_penalty", "ue_penalty", "ue"}:
                overrides["underexposure_penalty"] = val
            elif k in {"editability_penalty", "edit_penalty", "edit"}:
                overrides["editability_penalty"] = val
            elif k in {"cap_underexposure_penalty", "cap_ue"}:
                overrides["cap_underexposure_penalty"] = val
            elif k in {"cap_editability_penalty", "cap_edit"}:
                overrides["cap_editability_penalty"] = val
            elif k in {"keep_threshold", "keep_thresh", "keep"}:
                overrides["keep_threshold"] = val
            elif k in {"reject_threshold", "reject_thresh", "reject"}:
                overrides["reject_threshold"] = val
            else:
                overrides[k] = val

    return overrides


def extract_photo_number(filename: str, default_idx: int) -> int:
    """Extracts numeric photo index from filename (e.g. 'ARSB Sam (42 of 237).jpg' -> 42)."""
    match = re.search(r"\((\d+)\s+of\s+\d+\)", filename)
    if match:
        return int(match.group(1))
    match_num = re.search(r"(\d+)", filename)
    if match_num:
        return int(match_num.group(1))
    return default_idx


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Sorts dataframe chronologically by capture time, falling back to photo number in filename."""
    time_cols = ["capture_time", "datetime_original", "timestamp", "exif_datetime", "created_at"]
    found_time_col = None
    for tc in time_cols:
        if tc in df.columns and df[tc].notna().any():
            found_time_col = tc
            break

    if found_time_col is not None:
        try:
            df["_parsed_time"] = pd.to_datetime(df[found_time_col], errors="coerce")
            if df["_parsed_time"].notna().sum() > 0:
                df = df.sort_values("_parsed_time").reset_index(drop=True)
                df = df.drop(columns=["_parsed_time"])
                return df
        except Exception:
            pass

    # Fall back to photo number extracted from filename
    df["photo_num"] = [
        extract_photo_number(row["filename"], idx + 1)
        for idx, row in df.iterrows()
    ]
    df = df.sort_values("photo_num").reset_index(drop=True)
    return df


def find_burst_split_boundary(
    df: pd.DataFrame,
    target_photo_num: Optional[int] = None,
    target_ratio: float = 0.70,
) -> Tuple[int, str]:
    """
    Finds the burst-safe split point.
    If target_photo_num is provided (e.g. 165 for SAM), finds boundary closest to that photo number.
    Otherwise, splits at the burst boundary nearest target_ratio (default 70%) of dataset length.
    Guarantees no burst group is split across tuning and holdout sets.
    Returns (split_index, split_description).
    """
    n = len(df)
    if n == 0:
        return 0, "Empty dataset"

    if "duplicate_group_id" not in df.columns:
        if target_photo_num is not None and "photo_num" in df.columns:
            matches = [i for i, row in df.iterrows() if row["photo_num"] > target_photo_num]
            split_idx = matches[0] if matches else min(target_photo_num, n)
        else:
            split_idx = int(round(target_ratio * n))
        return split_idx, f"Simple index split at {split_idx} (no burst data found)"

    valid_splits = []

    if target_photo_num is not None and "photo_num" in df.columns:
        for i in range(1, n):
            prev_group = df.iloc[i - 1].get("duplicate_group_id")
            curr_group = df.iloc[i].get("duplicate_group_id")
            if not prev_group or not curr_group or (prev_group != curr_group):
                p_num = df.iloc[i - 1]["photo_num"]
                dist = abs(p_num - target_photo_num)
                valid_splits.append((dist, i, p_num))
    else:
        target_idx = int(round(target_ratio * n))
        for i in range(1, n):
            prev_group = df.iloc[i - 1].get("duplicate_group_id")
            curr_group = df.iloc[i].get("duplicate_group_id")
            if not prev_group or not curr_group or (prev_group != curr_group):
                dist = abs(i - target_idx)
                valid_splits.append((dist, i, df.iloc[i - 1].get("photo_num", i)))

    if not valid_splits:
        split_idx = int(round(target_ratio * n))
        return split_idx, f"No burst boundary found; split at {split_idx}"

    valid_splits.sort(key=lambda x: (x[0], x[1]))
    best_dist, split_idx, last_photo_num = valid_splits[0]

    prev_fn = df.iloc[split_idx - 1]["filename"]
    next_fn = df.iloc[split_idx]["filename"] if split_idx < n else "END"
    desc = (
        f"Split after photo {last_photo_num} (`{prev_fn}`) before `{next_fn}` "
        f"(index {split_idx}, {split_idx}/{n} = {split_idx/n*100:.1f}%)"
    )
    return split_idx, desc


def load_components_dataframe(output_dir: Path) -> pd.DataFrame:
    """Loads or generates score components from pipeline output directory."""
    df: Optional[pd.DataFrame] = None

    candidates = [
        output_dir / "eval_components.csv",
        output_dir / "scoring_components.csv",
        Path("/tmp/df_diag.csv"),
    ]
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c)
            break

    export_csv = output_dir / "final_export.csv"
    df_exp = pd.read_csv(export_csv) if export_csv.exists() else None

    if df is None:
        if df_exp is not None:
            df = pd.DataFrame()
            df["filename"] = df_exp["Filename"]
            df["classification"] = df_exp["Decision"]
            df["classification_score"] = df_exp["Classification Score"].fillna(0.0)
            df["is_best_frame"] = df_exp["Best Frame"].fillna("Yes")
            df["duplicate_group_id"] = df_exp["Duplicate Group"].fillna("")
            df["burst_size"] = 1
            df["term_ss"] = 0.0
            df["term_sv"] = 0.0
            df["term_fc"] = 0.0
            df["term_fs"] = 0.0
            df["penalty_noise"] = 0.0
            df["penalty_ue"] = 0.0
            df["penalty_expr"] = 0.0
            df["penalty_edit"] = 0.0
            df["subject_sharpness"] = 50.0
        else:
            raise FileNotFoundError(
                f"Could not find valid pipeline evaluation files in '{output_dir}'. "
                "Expected 'eval_components.csv' or 'final_export.csv'."
            )

    # Normalize column names
    if "final_score" in df.columns and "classification_score" not in df.columns:
        df["classification_score"] = df["final_score"]

    if "duplicate_group_id" not in df.columns:
        if df_exp is not None and "Duplicate Group" in df_exp.columns:
            dup_map = dict(zip(df_exp["Filename"], df_exp["Duplicate Group"].fillna("")))
            df["duplicate_group_id"] = df["filename"].map(dup_map).fillna("")
        else:
            df["duplicate_group_id"] = ""

    if "eye_state" not in df.columns:
        if df_exp is not None and "Eye State" in df_exp.columns:
            eye_map = dict(zip(df_exp["Filename"], df_exp["Eye State"].fillna("")))
            df["eye_state"] = df["filename"].map(eye_map).fillna("")
        else:
            df["eye_state"] = ""

    if "mean_brightness" not in df.columns:
        if "average_brightness" in df.columns:
            df["mean_brightness"] = df["average_brightness"]
        else:
            df["mean_brightness"] = 100.0

    if "face_count" not in df.columns:
        if "face_confidence" in df.columns:
            df["face_count"] = df["face_confidence"].apply(lambda fc: 1 if fc > 0 else 0)
        else:
            df["face_count"] = 0

    return df


def recompute_scores_and_classification(
    df: pd.DataFrame, overrides: Dict[str, float]
) -> pd.DataFrame:
    """Recomputes classification and score offline using provided overrides."""
    df_out = df.copy()

    ue_pen_override = overrides.get("underexposure_penalty")
    edit_pen_override = overrides.get("editability_penalty")
    cap_ue = overrides.get("cap_underexposure_penalty")
    cap_edit = overrides.get("cap_editability_penalty")
    keep_thresh = overrides.get("keep_threshold", 60.0)
    reject_thresh = overrides.get("reject_threshold", 40.0)

    new_scores = []
    new_classes = []
    new_ue_pens = []
    new_edit_pens = []

    for _, row in df.iterrows():
        term_ss = float(row.get("term_ss", row.get("subject_sharpness_pts", 0.0)))
        term_sv = float(row.get("term_sv", row.get("subject_visibility_pts", 0.0)))
        term_fc = float(row.get("term_fc", row.get("face_confidence_pts", 0.0)))
        term_fs = float(row.get("term_fs", row.get("face_sharpness_pts", 0.0)))
        pen_noise = float(row.get("penalty_noise", 0.0))
        pen_expr = float(row.get("penalty_expr", 0.0))
        orig_ue = float(row.get("penalty_ue", 0.0))
        orig_edit = float(row.get("penalty_edit", 0.0))

        if ue_pen_override is not None:
            p_ue = float(ue_pen_override)
        elif cap_ue is not None:
            p_ue = min(orig_ue, float(cap_ue))
        else:
            p_ue = orig_ue

        if edit_pen_override is not None:
            p_edit = float(edit_pen_override)
        elif cap_edit is not None:
            p_edit = min(orig_edit, float(cap_edit))
        else:
            p_edit = orig_edit

        score = term_ss + term_sv + term_fc + term_fs - pen_noise - p_ue - pen_expr - p_edit
        ss_val = float(row.get("subject_sharpness", 50.0))
        is_best = str(row.get("is_best_frame", "Yes")).lower() in {"yes", "true", "1"}

        if score < reject_thresh or ss_val < 10.0:
            classification = "REJECT"
        elif score >= keep_thresh and ss_val > 30.0:
            classification = "KEEP" if is_best else "REVIEW"
        else:
            classification = "REVIEW"

        new_scores.append(round(score, 2))
        new_classes.append(classification)
        new_ue_pens.append(round(p_ue, 2))
        new_edit_pens.append(round(p_edit, 2))

    df_out["classification_score"] = new_scores
    df_out["classification"] = new_classes
    df_out["penalty_ue"] = new_ue_pens
    df_out["penalty_edit"] = new_edit_pens

    return df_out


def compute_subset_metrics(name: str, sub_df: pd.DataFrame) -> Dict[str, Any]:
    """Computes summary statistics for a dataset partition (Stage 2b format)."""
    total = len(sub_df)
    keeps = sub_df[sub_df["in_my_keeps"] == "yes"]
    non_keeps = sub_df[sub_df["in_my_keeps"] == "no"]

    n_k = len(keeps)
    n_nk = len(non_keeps)

    k_keep = int((keeps["classification"] == "KEEP").sum())
    k_rev = int((keeps["classification"] == "REVIEW").sum())
    k_rej = int((keeps["classification"] == "REJECT").sum())

    nk_keep = int((non_keeps["classification"] == "KEEP").sum())
    nk_rev = int((non_keeps["classification"] == "REVIEW").sum())
    nk_rej = int((non_keeps["classification"] == "REJECT").sum())

    tool_keep = k_keep + nk_keep
    tool_rev = k_rev + nk_rev
    tool_rej = k_rej + nk_rej

    keep_prec = (k_keep / tool_keep * 100.0) if tool_keep > 0 else 0.0

    return {
        "name": name,
        "total": total,
        "n_keeps": n_k,
        "keeps_in_keep": k_keep,
        "keeps_in_keep_pct": (k_keep / n_k * 100.0) if n_k > 0 else 0.0,
        "keeps_in_rev": k_rev,
        "keeps_in_rev_pct": (k_rev / n_k * 100.0) if n_k > 0 else 0.0,
        "keeps_in_rej": k_rej,
        "keeps_in_rej_pct": (k_rej / n_k * 100.0) if n_k > 0 else 0.0,
        "n_non_keeps": n_nk,
        "non_keeps_in_keep": nk_keep,
        "non_keeps_in_keep_pct": (nk_keep / n_nk * 100.0) if n_nk > 0 else 0.0,
        "non_keeps_in_rev": nk_rev,
        "non_keeps_in_rev_pct": (nk_rev / n_nk * 100.0) if n_nk > 0 else 0.0,
        "non_keeps_in_rej": nk_rej,
        "non_keeps_in_rej_pct": (nk_rej / n_nk * 100.0) if n_nk > 0 else 0.0,
        "tool_keep": tool_keep,
        "tool_rev": tool_rev,
        "tool_rej": tool_rej,
        "keep_precision": keep_prec,
        "review_pile_size": tool_rev,
        "review_pile_pct": (tool_rev / total * 100.0) if total > 0 else 0.0,
    }


def format_summary_markdown(m: Dict[str, Any]) -> str:
    """Formats single partition metrics into a clean Markdown block."""
    lines = [
        f"### {m['name']} (N={m['total']})",
        "",
        "| Category | Landed in KEEP | Landed in REVIEW | Landed in REJECT | Total |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Photographer Keeps** | **{m['keeps_in_keep']}** ({m['keeps_in_keep_pct']:.1f}%) | {m['keeps_in_rev']} ({m['keeps_in_rev_pct']:.1f}%) | {m['keeps_in_rej']} ({m['keeps_in_rej_pct']:.1f}%) | {m['n_keeps']} |",
        f"| **Non-Keeps** | {m['non_keeps_in_keep']} ({m['non_keeps_in_keep_pct']:.1f}%) | {m['non_keeps_in_rev']} ({m['non_keeps_in_rev_pct']:.1f}%) | {m['non_keeps_in_rej']} ({m['non_keeps_in_rej_pct']:.1f}%) | {m['n_non_keeps']} |",
        f"| **Total Tool Decision** | **{m['tool_keep']}** | **{m['tool_rev']}** | **{m['tool_rej']}** | {m['total']} |",
        "",
        f"- **KEEP Precision** (% of tool KEEP in photographer keeps): **{m['keep_precision']:.1f}%** ({m['keeps_in_keep']}/{m['tool_keep']})",
        f"- **REVIEW Pile Size**: **{m['review_pile_size']}** ({m['review_pile_pct']:.1f}% of set)",
        "",
    ]
    return "\n".join(lines)


def format_candidate_models_table(
    partition_name: str,
    metrics_by_model: Dict[str, Dict[str, Any]],
) -> str:
    """Formats candidate models comparison into standard Stage 3a markdown table."""
    lines = [
        f"### {partition_name}",
        "",
        "| Model | Keeps in REJ (cnt/%) | REJ size (cnt/%) | KEEP size (cnt/%) | KEEP prec | REVIEW size (cnt/%) | Recall@30% | Recall@20% | Avg Pct Rank | Burst Pick Agr (model / random) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model_name, m in metrics_by_model.items():
        k_in_rej_str = f"{m['keeps_in_rej']} ({m['keeps_in_rej_pct']:.1f}%)"
        rej_size_str = f"{m['tool_rej']} ({m['tool_rej_pct']:.1f}%)"
        keep_size_str = f"{m['tool_keep']} ({m['tool_keep_pct']:.1f}%)"
        keep_prec_str = f"{m['keep_precision']:.1f}%"
        rev_size_str = f"{m['tool_rev']} ({m['tool_rev_pct']:.1f}%)"
        rec30_str = f"{m['recall_top30']:.1f}%"
        rec20_str = f"{m['recall_top20']:.1f}%"
        avg_rank_str = f"{m['avg_pct_rank']:.1f}"
        burst_str = f"{m['burst_agreement_pct']:.1f}% / {m['burst_random_pct']:.1f}%"

        lines.append(
            f"| **{model_name}** | {k_in_rej_str} | {rej_size_str} | {keep_size_str} | {keep_prec_str} | {rev_size_str} | {rec30_str} | {rec20_str} | {avg_rank_str} | {burst_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_candidate_models_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes scores and classifications for all candidate models (M0 through M4)
    and attaches them as columns on the dataframe.
    """
    df_out = df.copy()
    raw_ss = df_out["subject_sharpness"].values
    local_ss_pct = compute_local_percentiles(raw_ss, window_before=20, window_after=20)
    whole_ss_pct = compute_whole_percentiles(raw_ss)
    hard_fails, reasons = compute_hard_fails(df_out, local_ss_pct)

    df_out["local_ss_pct"] = local_ss_pct
    df_out["whole_ss_pct"] = whole_ss_pct
    df_out["hard_fail"] = hard_fails
    df_out["hard_fail_reason"] = reasons

    s0, c0 = run_model_m0(df_out)
    df_out["m0_score"] = s0
    df_out["m0_class"] = c0

    s1, c1 = run_model_m1(df_out)
    df_out["m1_score"] = s1
    df_out["m1_class"] = c1

    s2, c2 = run_model_m2(df_out, local_ss_pct, hard_fails)
    df_out["m2_score"] = s2
    df_out["m2_class"] = c2

    s3, c3 = run_model_m3(df_out, whole_ss_pct, hard_fails)
    df_out["m3_score"] = s3
    df_out["m3_class"] = c3

    s4, c4 = run_model_m4(df_out, local_ss_pct, hard_fails)
    df_out["m4_score"] = s4
    df_out["m4_class"] = c4

    s5a, c5a = run_model_m5a(df_out)
    df_out["m5a_score"] = s5a
    df_out["m5a_class"] = c5a

    s5b, c5b = run_model_m5b(df_out)
    df_out["m5b_score"] = s5b
    df_out["m5b_class"] = c5b

    s5c, c5c = run_model_m5c(df_out)
    df_out["m5c_score"] = s5c
    df_out["m5c_class"] = c5c

    return df_out


def evaluate_dataset_candidates(
    df_enriched: pd.DataFrame,
    split_idx: int,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Evaluates M0 through M5c across Whole, Tuning, and Holdout partitions.
    """
    tuning_df = df_enriched.iloc[:split_idx].copy()
    holdout_df = df_enriched.iloc[split_idx:].copy()

    partitions = {
        "Whole Set": df_enriched,
        "Tuning Set": tuning_df,
        "Holdout Set": holdout_df,
    }

    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for part_name, sub_df in partitions.items():
        results[part_name] = {}
        for m in ["M0", "M1", "M2", "M3", "M4", "M5a", "M5b", "M5c"]:
            score_col = f"{m.lower()}_score"
            class_col = f"{m.lower()}_class"
            results[part_name][m] = evaluate_model_metrics(sub_df, score_col, class_col)

    return results


def evaluate_dataset(
    output_dir: Path,
    keeps_dir: Path,
    csv_output_path: Optional[Path] = None,
    overrides: Optional[Dict[str, float]] = None,
    target_photo_num: Optional[int] = 165,
    target_ratio: float = 0.70,
    dataset_name: str = "Dataset",
    run_candidates: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """
    Main evaluation routine. Supports single override (Stage 2b) and candidate models (Stage 3a).
    """
    if overrides is None:
        overrides = {}

    if not keeps_dir.exists():
        raise FileNotFoundError(f"Keeps folder does not exist: {keeps_dir}")

    keep_filenames = {
        f.name
        for f in keeps_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
    }

    df = load_components_dataframe(output_dir)

    df["in_my_keeps"] = df["filename"].apply(
        lambda fn: "yes" if fn in keep_filenames else "no"
    )

    df = sort_chronologically(df)

    if "burst_size" not in df.columns:
        if "duplicate_group_id" in df.columns:
            counts = df["duplicate_group_id"].value_counts().to_dict()
            df["burst_size"] = df["duplicate_group_id"].apply(
                lambda gid: counts.get(gid, 1) if pd.notna(gid) and gid else 1
            )
        else:
            df["burst_size"] = 1

    # Determine burst split boundary
    is_sam = "sam" in dataset_name.lower() or "sam" in str(output_dir).lower()
    p_num_target = target_photo_num if is_sam else None

    split_idx, split_desc = find_burst_split_boundary(
        df, target_photo_num=p_num_target, target_ratio=target_ratio
    )

    # If run_candidates is True, execute Stage 3a candidate models pipeline
    if run_candidates and not overrides:
        df_enriched = run_candidate_models_pipeline(df)
        candidate_metrics = evaluate_dataset_candidates(df_enriched, split_idx)

        if csv_output_path:
            csv_path = Path(csv_output_path)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df_enriched.to_csv(csv_path, index=False)

        return df_enriched, candidate_metrics, split_desc

    # Otherwise, execute Stage 2b evaluation (with or without overrides)
    if overrides:
        df = recompute_scores_and_classification(df, overrides)

    tuning_df = df.iloc[:split_idx].copy()
    holdout_df = df.iloc[split_idx:].copy()

    metrics = {
        "whole": compute_subset_metrics("WHOLE SET", df),
        "tuning": compute_subset_metrics("TUNING SET", tuning_df),
        "holdout": compute_subset_metrics("HOLDOUT SET", holdout_df),
    }

    df_export = pd.DataFrame()
    df_export["filename"] = df["filename"]
    df_export["in_my_keeps"] = df["in_my_keeps"]
    df_export["classification"] = df["classification"]
    df_export["classification_score"] = df["classification_score"]
    df_export["is_best_frame"] = df["is_best_frame"]
    df_export["burst_size"] = df["burst_size"]
    df_export["subject_sharpness"] = df.get("term_ss", df.get("subject_sharpness_pts", 0.0))
    df_export["subject_visibility"] = df.get("term_sv", df.get("subject_visibility_pts", 0.0))
    df_export["face_confidence"] = df.get("term_fc", df.get("face_confidence_pts", 0.0))
    df_export["face_sharpness"] = df.get("term_fs", df.get("face_sharpness_pts", 0.0))
    df_export["noise_penalty"] = df.get("penalty_noise", 0.0)
    df_export["underexposure_penalty"] = df["penalty_ue"]
    df_export["expression_penalty"] = df.get("penalty_expr", 0.0)
    df_export["editability_penalty"] = df["penalty_edit"]

    if csv_output_path:
        csv_path = Path(csv_output_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df_export.to_csv(csv_path, index=False)

    return df_export, metrics, split_desc


def parse_dataset_spec(spec: str) -> Tuple[str, Path, Path]:
    """Parses a dataset specification in NAME:OUTPUT_DIR:KEEPS_DIR format."""
    parts = spec.strip().split(":")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid dataset specification '{spec}'. Format must be NAME:OUTPUT_DIR:KEEPS_DIR"
        )
    name = parts[0].strip(' "\'')
    out_str = parts[1].strip(' "\'')
    keeps_str = parts[2].strip(' "\'')
    return name, Path(out_str), Path(keeps_str)


def main():
    parser = argparse.ArgumentParser(
        description="Local AI Culling - Candidate Scoring Models Evaluation Harness (Stage 3a)"
    )
    parser.add_argument(
        "pipeline_output",
        type=str,
        nargs="?",
        default=None,
        help="Path to pipeline output directory (optional if --dataset is used)",
    )
    parser.add_argument(
        "keeps_folder",
        type=str,
        nargs="?",
        default=None,
        help="Path to photographer keeps directory (optional if --dataset is used)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        action="append",
        help="Repeatable dataset specification: NAME:OUTPUT_DIR:KEEPS_DIR",
    )
    parser.add_argument(
        "--csv-output",
        "-o",
        type=str,
        default=None,
        help="Path to save per-photo evaluation CSV",
    )
    parser.add_argument(
        "--override",
        type=str,
        action="append",
        help="Offline override string (e.g. 'underexposure_penalty=0')",
    )

    args = parser.parse_args()

    # Build dataset list
    datasets: List[Tuple[str, Path, Path]] = []
    if args.dataset:
        for d_spec in args.dataset:
            datasets.append(parse_dataset_spec(d_spec))
    elif args.pipeline_output and args.keeps_folder:
        out_p = Path(args.pipeline_output)
        k_p = Path(args.keeps_folder)
        d_name = "SAM" if ("sam" in str(out_p).lower() or "sam" in str(k_p).lower()) else "Dataset"
        datasets.append((d_name, out_p, k_p))
    else:
        parser.error(
            "Must provide either positional 'pipeline_output' and 'keeps_folder' "
            "or one or more '--dataset NAME:OUTPUT_DIR:KEEPS_DIR' arguments."
        )

    overrides = parse_overrides(args.override)

    print("==================================================")
    print(" Local AI Culling - Scoring Evaluation Harness")
    print("==================================================")
    for name, out_dir, keeps_dir in datasets:
        print(f"Dataset [{name}]:\n  Output: {out_dir}\n  Keeps:  {keeps_dir}")
    if overrides:
        print(f"Active Overrides: {overrides}")
    print("==================================================\n")

    # If running with overrides (Stage 2b legacy mode)
    if overrides:
        for name, out_dir, keeps_dir in datasets:
            try:
                _, metrics, split_desc = evaluate_dataset(
                    output_dir=out_dir,
                    keeps_dir=keeps_dir,
                    csv_output_path=Path(args.csv_output) if args.csv_output else None,
                    overrides=overrides,
                    dataset_name=name,
                )
                print(f"## Dataset: {name}")
                print(f"Burst Split Boundary:\n  {split_desc}\n")
                print(format_summary_markdown(metrics["whole"]))
                print(format_summary_markdown(metrics["tuning"]))
                print(format_summary_markdown(metrics["holdout"]))
            except Exception as e:
                print(f"Error evaluating dataset {name}: {e}", file=sys.stderr)
                sys.exit(1)
        return

    # Stage 3a Candidate Models Evaluation Mode
    evaluated_datasets = []
    for name, out_dir, keeps_dir in datasets:
        try:
            df_exp, cand_metrics, split_desc = evaluate_dataset(
                output_dir=out_dir,
                keeps_dir=keeps_dir,
                csv_output_path=Path(args.csv_output) if args.csv_output else None,
                overrides=None,
                dataset_name=name,
                run_candidates=True,
            )
            evaluated_datasets.append((name, df_exp, cand_metrics, split_desc))
        except Exception as e:
            print(f"Error evaluating dataset {name}: {e}", file=sys.stderr)
            sys.exit(1)

    # Print report per dataset
    for name, df_exp, cand_metrics, split_desc in evaluated_datasets:
        print(f"## Dataset: {name} (N={len(df_exp)})")
        print(f"Burst Split Boundary:\n  {split_desc}\n")
        print(format_candidate_models_table(f"Whole Set ({name})", cand_metrics["Whole Set"]))
        print(format_candidate_models_table(f"Tuning Set ({name})", cand_metrics["Tuning Set"]))
        print(format_candidate_models_table(f"Holdout Set ({name})", cand_metrics["Holdout Set"]))

    # If more than one dataset was supplied, report Combined
    if len(evaluated_datasets) > 1:
        print("## Combined Datasets Report")
        combined_dfs = [d[1] for d in evaluated_datasets]
        df_combined = pd.concat(combined_dfs, ignore_index=True)

        # For combined tuning / holdout, gather based on split boundaries
        combined_tuning_list = []
        combined_holdout_list = []
        for name, df_exp, _, _ in evaluated_datasets:
            is_sam = "sam" in name.lower()
            split_idx, _ = find_burst_split_boundary(
                df_exp, target_photo_num=165 if is_sam else None, target_ratio=0.70
            )
            combined_tuning_list.append(df_exp.iloc[:split_idx])
            combined_holdout_list.append(df_exp.iloc[split_idx:])

        df_comb_tuning = pd.concat(combined_tuning_list, ignore_index=True)
        df_comb_holdout = pd.concat(combined_holdout_list, ignore_index=True)

        comb_partitions = {
            "Whole Set (Combined)": df_combined,
            "Tuning Set (Combined)": df_comb_tuning,
            "Holdout Set (Combined)": df_comb_holdout,
        }

        for part_name, sub_df in comb_partitions.items():
            metrics_by_model = {}
            for m in ["M0", "M1", "M2", "M3", "M4", "M5a", "M5b", "M5c"]:
                metrics_by_model[m] = evaluate_model_metrics(
                    sub_df, f"{m.lower()}_score", f"{m.lower()}_class"
                )
            print(format_candidate_models_table(part_name, metrics_by_model))

    if args.csv_output:
        print(f"Per-photo CSV saved to: {args.csv_output}")


if __name__ == "__main__":
    main()
