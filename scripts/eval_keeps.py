#!/usr/bin/env python3
"""
Evaluation Harness against Photographer Keeps (Stage 2b)

Evaluates AI culling outputs against a photographer's curated keep selection folder.
Supports offline metric re-evaluation and threshold overrides without modifying
any pipeline or model code.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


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


def find_burst_split_boundary(
    df: pd.DataFrame, target_photo_num: int = 165
) -> Tuple[int, str]:
    """
    Finds the burst-safe split point nearest to target_photo_num.
    Guarantees no burst group is split across the tuning and holdout sets.
    Returns (split_index, split_description).
    """
    if "duplicate_group_id" not in df.columns:
        split_idx = min(target_photo_num, len(df))
        return split_idx, f"Simple index split at {split_idx} (no burst data found)"

    n = len(df)
    valid_splits = []

    # Check every boundary between photo i and i+1
    for i in range(1, n):
        prev_group = df.iloc[i - 1].get("duplicate_group_id")
        curr_group = df.iloc[i].get("duplicate_group_id")

        # If neither is in a group, or they belong to different groups, boundary is valid
        if not prev_group or not curr_group or (prev_group != curr_group):
            photo_num = df.iloc[i - 1]["photo_num"]
            distance = abs(photo_num - target_photo_num)
            valid_splits.append((distance, i, photo_num))

    if not valid_splits:
        split_idx = min(target_photo_num, n)
        return split_idx, f"No burst boundary found; split at {split_idx}"

    # Pick the split with minimum distance to target_photo_num
    valid_splits.sort(key=lambda x: (x[0], x[1]))
    best_dist, split_idx, last_photo_num = valid_splits[0]

    prev_fn = df.iloc[split_idx - 1]["filename"]
    next_fn = df.iloc[split_idx]["filename"] if split_idx < n else "END"
    desc = (
        f"Split after photo {last_photo_num} (`{prev_fn}`) before `{next_fn}` "
        f"(index {split_idx}, distance {best_dist} from target {target_photo_num})"
    )
    return split_idx, desc


def load_components_dataframe(output_dir: Path) -> pd.DataFrame:
    """Loads or generates score components from pipeline output directory."""
    df: Optional[pd.DataFrame] = None

    # 1. Check for pre-saved eval_components.csv or scoring_components.csv or /tmp/df_diag.csv
    candidates = [
        output_dir / "eval_components.csv",
        output_dir / "scoring_components.csv",
        Path("/tmp/df_diag.csv"),
    ]
    for c in candidates:
        if c.exists():
            df = pd.read_csv(c)
            break

    # 2. Check for final_export.csv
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

        # Apply UE penalty override or cap
        if ue_pen_override is not None:
            p_ue = float(ue_pen_override)
        elif cap_ue is not None:
            p_ue = min(orig_ue, float(cap_ue))
        else:
            p_ue = orig_ue

        # Apply Editability penalty override or cap
        if edit_pen_override is not None:
            p_edit = float(edit_pen_override)
        elif cap_edit is not None:
            p_edit = min(orig_edit, float(cap_edit))
        else:
            p_edit = orig_edit

        # Base mathematical score
        score = term_ss + term_sv + term_fc + term_fs - pen_noise - p_ue - pen_expr - p_edit

        ss_val = float(row.get("subject_sharpness", 50.0))
        is_best = str(row.get("is_best_frame", "Yes")).lower() in {"yes", "true", "1"}

        # Decision matrix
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
    """Computes summary statistics for a dataset partition."""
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


def evaluate_dataset(
    output_dir: Path,
    keeps_dir: Path,
    csv_output_path: Optional[Path] = None,
    overrides: Optional[Dict[str, float]] = None,
    target_photo_num: int = 165,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], str]:
    """
    Main evaluation routine.
    Returns (per_photo_df, metrics_by_partition, split_description).
    """
    if overrides is None:
        overrides = {}

    if not keeps_dir.exists():
        raise FileNotFoundError(f"Keeps folder does not exist: {keeps_dir}")

    # 1. Identify photos in keeps folder
    keep_filenames = {
        f.name
        for f in keeps_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
    }

    # 2. Load component metrics
    df = load_components_dataframe(output_dir)

    # Label ground-truth keeps
    df["in_my_keeps"] = df["filename"].apply(
        lambda fn: "yes" if fn in keep_filenames else "no"
    )

    # Sort photos chronologically by photo number
    df["photo_num"] = [
        extract_photo_number(row["filename"], idx + 1)
        for idx, row in df.iterrows()
    ]
    df = df.sort_values("photo_num").reset_index(drop=True)

    # Ensure burst sizes and duplicate group exist
    if "burst_size" not in df.columns:
        if "duplicate_group_id" in df.columns:
            counts = df["duplicate_group_id"].value_counts().to_dict()
            df["burst_size"] = df["duplicate_group_id"].apply(
                lambda gid: counts.get(gid, 1) if pd.notna(gid) and gid else 1
            )
        else:
            df["burst_size"] = 1

    # 3. Apply overrides if present
    if overrides:
        df = recompute_scores_and_classification(df, overrides)

    # 4. Determine burst-safe split boundary
    split_idx, split_desc = find_burst_split_boundary(df, target_photo_num)

    tuning_df = df.iloc[:split_idx].copy()
    holdout_df = df.iloc[split_idx:].copy()

    # 5. Compute metrics for each partition
    metrics = {
        "whole": compute_subset_metrics("WHOLE SET", df),
        "tuning": compute_subset_metrics("TUNING SET", tuning_df),
        "holdout": compute_subset_metrics("HOLDOUT SET", holdout_df),
    }

    # 6. Format per-photo CSV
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
        csv_output_path = Path(csv_output_path)
        csv_output_path.parent.mkdir(parents=True, exist_ok=True)
        df_export.to_csv(csv_output_path, index=False)

    return df_export, metrics, split_desc


def main():
    parser = argparse.ArgumentParser(
        description="Local AI Culling - Keeps Evaluation Harness"
    )
    parser.add_argument(
        "pipeline_output",
        type=str,
        help="Path to pipeline output directory (e.g. /tmp/output_sam or output)",
    )
    parser.add_argument(
        "keeps_folder",
        type=str,
        help="Path to photographer keeps directory (e.g. test_datasets/SAM_my_keeps)",
    )
    parser.add_argument(
        "--csv-output",
        "-o",
        type=str,
        default="/tmp/eval_keeps_per_photo.csv",
        help="Path to save per-photo evaluation CSV (default: /tmp/eval_keeps_per_photo.csv)",
    )
    parser.add_argument(
        "--override",
        type=str,
        action="append",
        help="Offline override string (e.g. 'underexposure_penalty=0' or 'cap_ue=5,cap_edit=5')",
    )

    args = parser.parse_args()

    pipeline_output_path = Path(args.pipeline_output)
    keeps_path = Path(args.keeps_folder)
    csv_path = Path(args.csv_output)

    overrides = parse_overrides(args.override)

    print("==================================================")
    print(" Local AI Culling - Keeps Evaluation Harness")
    print("==================================================")
    print(f"Pipeline Output: {pipeline_output_path}")
    print(f"Keeps Folder:    {keeps_path}")
    print(f"CSV Destination: {csv_path}")
    if overrides:
        print(f"Active Overrides: {overrides}")
    print("==================================================\n")

    try:
        _, metrics, split_desc = evaluate_dataset(
            output_dir=pipeline_output_path,
            keeps_dir=keeps_path,
            csv_output_path=csv_path,
            overrides=overrides,
        )
    except Exception as e:
        print(f"Error during evaluation: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Burst Split Boundary:\n  {split_desc}\n")
    print(format_summary_markdown(metrics["whole"]))
    print(format_summary_markdown(metrics["tuning"]))
    print(format_summary_markdown(metrics["holdout"]))
    print(f"Per-photo CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
