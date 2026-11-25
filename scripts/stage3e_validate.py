#!/usr/bin/env python3
"""
Stage 3e — Re-Validation, YOLO-Free Sharpness (S1–S4), & Lighter Personalization (P, P_small, T).

Implements:
  - Part 0: True profile-based M0/M2/M5a/M5b/M5c verification against earlier runs.
  - Part A: YOLO-free sharpness candidates S1..S4 on grayscale previews with M5 (R in {0.2, 0.3, 0.4}),
            overlap vs S0 at R=0.3, selection rule, and contact sheets.
  - Part B: Lighter personalization (P, P_small, F_full, T, Q, R; C in {0.01, 0.1}):
            Protocol (i) chronological K in {8, 16};
            Protocol (ii) favourites-from-anywhere K in {4, 8, 16, 24} x 20 seeds x 5-fold CV.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.candidates import (
    compute_hard_fails,
    compute_local_medians,
    compute_local_percentiles,
    run_model_m0,
    run_model_m5,
    run_model_m5a,
    run_model_m5b,
    run_model_m5c,
)
from scripts.eval_keeps import load_components_dataframe, sort_chronologically
from scripts.stage3c_expression import extract_or_load_dataset_features, load_dataset_dataframe
from scripts.stage3d_personalize import (
    FIXED_FEATURES,
    build_part_b_features,
    evaluate_test_ranking,
    find_k_keeps_burst_boundary,
)
from scripts.taste_experiment import get_5_fold_boundaries


P_FEATURES: List[str] = [c for c in FIXED_FEATURES if not c.startswith("crop_siglip_")]
P_SMALL_FEATURES: List[str] = [
    "mp_smile_mean",
    "mp_blink_max",
    "mp_jaw_open_mean",
    "mp_eye_squint_mean",
    "mp_gaze_offset_mean",
    "mp_brow_raise_mean",
    "has_face",
]
T_FEATURES: List[str] = ["local_sharpness_pct", "mean_brightness"]


def compute_preview_sharpness_measures(
    gray: np.ndarray,
    largest_face_box: Optional[List[float]] = None,
    orig_w: Optional[int] = None,
    orig_h: Optional[int] = None,
) -> Tuple[float, float, float, float]:
    """
    Computes S1, S2, S3, S4 on a grayscale cached preview:
      - S1: Laplacian variance of whole preview
      - S2: 90th percentile of per-tile Laplacian variance over an 8x8 grid
      - S3: Laplacian variance of central 50% crop (middle half in W and H)
      - S4: Laplacian variance inside largest YuNet (0.7) face box mapped to preview, else S2
    """
    ph, pw = gray.shape[:2]
    s1 = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    tile_vars: List[float] = []
    for row_strip in np.array_split(gray, 8, axis=0):
        for tile in np.array_split(row_strip, 8, axis=1):
            if tile.size > 0:
                tile_vars.append(float(cv2.Laplacian(tile, cv2.CV_64F).var()))
    s2 = float(np.percentile(tile_vars, 90.0)) if tile_vars else s1

    y1, y2 = ph // 4, ph - ph // 4
    x1, x2 = pw // 4, pw - pw // 4
    center_crop = gray[y1:y2, x1:x2]
    s3 = float(cv2.Laplacian(center_crop, cv2.CV_64F).var()) if center_crop.size > 0 else s1

    s4 = s2
    if largest_face_box is not None and orig_w and orig_h and orig_w > 0 and orig_h > 0:
        bx, by, bw, bh = largest_face_box
        sx = float(pw) / float(orig_w)
        sy = float(ph) / float(orig_h)
        fx1 = max(0, int(round(bx * sx)))
        fy1 = max(0, int(round(by * sy)))
        fx2 = min(pw, int(round((bx + bw) * sx)))
        fy2 = min(ph, int(round((by + bh) * sy)))
        if fx2 > fx1 + 1 and fy2 > fy1 + 1:
            face_patch = gray[fy1:fy2, fx1:fx2]
            s4 = float(cv2.Laplacian(face_patch, cv2.CV_64F).var())

    return s1, s2, s3, s4


def load_preview_sharpness_table(
    eval_df: pd.DataFrame,
    output_dir: Path,
    raw_faces: List[Dict[str, Any]],
    score_threshold: float = 0.7,
) -> pd.DataFrame:
    """Computes S0..S4 for every photo in eval_df (aligned with eval_df order)."""
    prev_dir = output_dir / ".internal" / "previews"
    raw_by_fn = {r["filename"]: r for r in raw_faces}

    rows: List[Dict[str, Any]] = []
    for _, r in eval_df.iterrows():
        fn = str(r["filename"])
        stem = Path(fn).stem
        prevs = sorted(prev_dir.glob(f"{stem}_*.jpg"))
        if not prevs:
            raise FileNotFoundError(f"Preview missing for {fn} in {prev_dir}")
        gray = cv2.imread(str(prevs[-1]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Could not read preview {prevs[-1]}")

        raw_rec = raw_by_fn[fn]
        kept = sorted([f for f in raw_rec["faces"] if f["score"] >= score_threshold], key=lambda x: x["area"], reverse=True)
        largest_box = kept[0]["box"] if kept else None
        s1, s2, s3, s4 = compute_preview_sharpness_measures(
            gray, largest_box, raw_rec.get("img_w"), raw_rec.get("img_h")
        )
        s0 = float(r["subject_sharpness"]) if pd.notna(r["subject_sharpness"]) else float("nan")
        rows.append({"filename": fn, "S0": s0, "S1": s1, "S2": s2, "S3": s3, "S4": s4})
    return pd.DataFrame(rows)


def apply_part_a_reject_rule(
    eval_df: pd.DataFrame,
    sharpness_vals: np.ndarray,
    r_ratio: float,
    pipeline_smiles: np.ndarray,
) -> np.ndarray:
    """
    M5 local-median sharpness rule (< r_ratio * 41-photo local median; skip if NaN)
    combined with:
      - mean_brightness < 12 or > 245
      - closed eyes ONLY when face_count == 1, eye_state == 'Both Eyes Closed', and pipeline_smile < 0.4
    """
    n = len(eval_df)
    local_meds = compute_local_medians(sharpness_vals, window_before=20, window_after=20)
    mean_br = eval_df.get("mean_brightness", eval_df.get("average_brightness", pd.Series(100.0, index=eval_df.index))).values
    eye_states = eval_df.get("eye_state", pd.Series("", index=eval_df.index)).fillna("").values
    face_counts = eval_df.get("face_count", pd.Series(0, index=eval_df.index)).fillna(0).values

    rejects = np.zeros(n, dtype=bool)
    for i in range(n):
        fail_sharp = False
        if not np.isnan(sharpness_vals[i]) and not np.isnan(local_meds[i]):
            fail_sharp = bool(sharpness_vals[i] < r_ratio * local_meds[i])
        fail_bright = bool(mean_br[i] < 12.0 or mean_br[i] > 245.0)
        smile_val = pipeline_smiles[i]
        smile_lt_04 = bool(not np.isnan(smile_val) and smile_val < 0.4)
        fail_eyes = bool(face_counts[i] == 1 and eye_states[i] == "Both Eyes Closed" and smile_lt_04)
        if fail_sharp or fail_bright or fail_eyes:
            rejects[i] = True
    return rejects


def build_part_a_contact_sheet(
    title: str,
    items: List[Tuple[str, Path, str, str]],
    out_path: Path,
    border_color: Tuple[int, int, int] = (230, 160, 40),
) -> Path:
    """Renders up to 24 full-res/preview tiles for Part A reject comparison."""
    sel = items[:24]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    pad, header_h, label_h = 10, 40, 34
    tw, th = 220, 190

    if not sel:
        img = Image.new("RGB", (800, 110), (24, 25, 28))
        draw = ImageDraw.Draw(img)
        draw.text((16, 16), title, fill=(255, 255, 255), font=font)
        draw.text((16, 52), "0 photos matched this criterion.", fill=(200, 200, 200), font=font)
        img.save(out_path, "JPEG", quality=90)
        return out_path

    cols = min(6, len(sel))
    rows = math.ceil(len(sel) / cols)
    cw, ch = tw + 2 * pad, th + label_h + 2 * pad
    sheet = Image.new("RGB", (cols * cw + 2 * pad, header_h + rows * ch + 2 * pad), (24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), f"{title} (showing {len(sel)} of {len(items)})", fill=(255, 255, 255), font=font)

    for idx, (dname, img_dir, fn, sub_lbl) in enumerate(sel):
        r_idx, c_idx = idx // cols, idx % cols
        x0, y0 = pad + c_idx * cw, header_h + pad + r_idx * ch
        bgr = cv2.imread(str(img_dir / fn))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pil.thumbnail((tw, th), Image.Resampling.LANCZOS)
        thumb = Image.new("RGB", (tw, th), (12, 12, 14))
        thumb.paste(pil, ((tw - pil.width) // 2, (th - pil.height) // 2))
        draw.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=(35, 37, 42), outline=border_color)
        sheet.paste(thumb, (x0 + pad, y0 + pad))
        short_fn = fn if len(fn) <= 24 else f"...{fn[-21:]}"
        draw.text((x0 + pad, y0 + pad + th + 4), f"[{dname}] {short_fn}", fill=(245, 245, 245), font=font)
        draw.text((x0 + pad, y0 + pad + th + 18), sub_lbl, fill=(210, 210, 210), font=font)

    sheet.save(out_path, "JPEG", quality=88)
    return out_path


def run_part0_revalidation(
    sam_eval: pd.DataFrame,
    att_eval: pd.DataFrame,
    sam_smiles: np.ndarray,
    att_smiles: np.ndarray,
) -> Dict[str, Any]:
    """Recomputes Stage 3b M0/M2/M5a/M5b/M5c numbers on true profile-built eval_components."""
    out: Dict[str, Any] = {}
    for dname, df, smiles in [("SAM", sam_eval, sam_smiles), ("ATTIRE", att_eval, att_smiles)]:
        k = (df["in_my_keeps"].astype(str).str.lower().isin({"yes", "1", "true"})).values
        _, c0 = run_model_m0(df)
        local_pct = compute_local_percentiles(df["subject_sharpness"].values.astype(float), window_before=20, window_after=20)
        hf2, _ = compute_hard_fails(df, local_pct)
        _, c5a = run_model_m5a(df)
        _, c5b = run_model_m5b(df)
        _, c5c = run_model_m5c(df)

        c0_rej = np.array(c0) == "REJECT"
        c5a_rej = np.array(c5a) == "REJECT"
        c5b_rej = np.array(c5b) == "REJECT"
        c5c_rej = np.array(c5c) == "REJECT"

        # Non-closed-eye M5b local-sharpness rejects
        local_meds = compute_local_medians(df["subject_sharpness"].values.astype(float), window_before=20, window_after=20)
        raw_ss = df["subject_sharpness"].values.astype(float)
        sharp_only = np.array([
            (not np.isnan(raw_ss[i]) and not np.isnan(local_meds[i]) and raw_ss[i] < 0.30 * local_meds[i])
            for i in range(len(df))
        ])
        eye_states = df.get("eye_state", pd.Series("", index=df.index)).fillna("").values
        face_counts = df.get("face_count", pd.Series(0, index=df.index)).fillna(0).values
        closed_eyes = (eye_states == "Both Eyes Closed") & (face_counts > 0)
        sharp_not_eyes = sharp_only & (~closed_eyes)

        out[dname] = {
            "M0": {"keeps_rej": int(np.sum(c0_rej & k)), "pile": int(np.sum(c0_rej))},
            "M2": {"keeps_rej": int(np.sum(hf2 & k)), "pile": int(np.sum(hf2))},
            "M5a": {"keeps_rej": int(np.sum(c5a_rej & k)), "pile": int(np.sum(c5a_rej))},
            "M5b": {"keeps_rej": int(np.sum(c5b_rej & k)), "pile": int(np.sum(c5b_rej))},
            "M5c": {"keeps_rej": int(np.sum(c5c_rej & k)), "pile": int(np.sum(c5c_rej))},
            "m5b_sharpness_non_closed_eyes_count": int(np.sum(sharp_not_eyes)),
            "m5b_sharpness_non_closed_eyes_fns": df.loc[sharp_not_eyes, "filename"].tolist(),
        }
    return out


def make_fav_from_anywhere_split(
    feat_df: pd.DataFrame,
    k: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """
    Protocol (ii) split helper:
      - Choose K of my keeps randomly (fixed seed) as picks (training positives)
      - Exclude any OTHER photo sharing duplicate_group_id with any pick from both training and evaluation
      - Partition the remaining non-pick photos into 5 contiguous burst-safe folds
    Returns dict with pick_indices, non_pick_indices, fold_bounds (relative to non_pick_indices),
    or None if K >= total keeps or folds cannot be formed.
    """
    is_keep = feat_df["is_keep"].values
    keep_indices = np.where(is_keep == 1)[0]
    if len(keep_indices) <= k:
        return None

    rng = np.random.RandomState(seed)
    picks = np.sort(rng.choice(keep_indices, size=k, replace=False))
    pick_set = set(int(i) for i in picks)
    pick_gids = set(str(feat_df.iloc[i]["duplicate_group_id"]) for i in picks)

    non_pick_indices: List[int] = []
    excluded_mates: List[int] = []
    for idx in range(len(feat_df)):
        if idx in pick_set:
            continue
        gid = str(feat_df.iloc[idx]["duplicate_group_id"])
        if gid in pick_gids:
            excluded_mates.append(idx)
        else:
            non_pick_indices.append(idx)

    if len(non_pick_indices) < 10:
        return None

    np_df = feat_df.iloc[non_pick_indices].reset_index(drop=True)
    if int(np_df["is_keep"].sum()) == 0 or int((np_df["is_keep"] == 0).sum()) == 0:
        return None

    try:
        bounds = get_5_fold_boundaries(np_df, group_col="duplicate_group_id")
    except ValueError:
        return None

    return {
        "picks": picks,
        "excluded_mates": excluded_mates,
        "non_pick_indices": np.array(non_pick_indices, dtype=int),
        "fold_bounds": bounds,
    }


def run_protocol_ii_favourites(
    dataset_name: str,
    feat_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    seeds: List[int],
    ks: List[int],
) -> Dict[str, Any]:
    """Runs Protocol (ii) favourites-from-anywhere across K in {4,8,16,24} and 20 seeds."""
    m5_scores_all, _ = run_model_m5(eval_df)
    model_specs: List[Tuple[str, Optional[List[str]], Optional[float], str]] = [
        ("P (C=0.1) [PRIMARY]", P_FEATURES, 0.1, "PRIMARY"),
        ("P (C=0.01) [EXP]", P_FEATURES, 0.01, "EXPLORATORY"),
        ("P_small (C=0.1) [EXP]", P_SMALL_FEATURES, 0.1, "EXPLORATORY"),
        ("P_small (C=0.01) [EXP]", P_SMALL_FEATURES, 0.01, "EXPLORATORY"),
        ("F_full (C=0.1) [EXP]", FIXED_FEATURES, 0.1, "EXPLORATORY"),
        ("F_full (C=0.01) [EXP]", FIXED_FEATURES, 0.01, "EXPLORATORY"),
        ("T (C=0.1) [EXP]", T_FEATURES, 0.1, "EXPLORATORY"),
        ("T (C=0.01) [EXP]", T_FEATURES, 0.01, "EXPLORATORY"),
        ("Q (M5) [EXP]", None, None, "EXPLORATORY"),
        ("R (Random)", None, None, "BASELINE"),
    ]

    results: Dict[int, List[Dict[str, Any]]] = {}
    for k in ks:
        per_model_stats: Dict[str, Dict[str, List[float]]] = {
            m[0]: {"auc": [], "r30": []} for m in model_specs
        }
        valid_seeds = 0
        for sd in seeds:
            split = make_fav_from_anywhere_split(feat_df, k=k, seed=sd)
            if split is None:
                continue
            valid_seeds += 1
            picks = split["picks"]
            np_idx = split["non_pick_indices"]
            bounds = split["fold_bounds"]

            y_np = feat_df.iloc[np_idx]["is_keep"].values
            n_np = len(np_idx)
            n_rem_keeps = int(np.sum(y_np))

            for m_label, cols, c_val, _ in model_specs:
                if m_label.startswith("Q "):
                    oof_scores = m5_scores_all[np_idx]
                elif m_label.startswith("R "):
                    oof_scores = np.random.RandomState(sd + 1000).uniform(0.0, 1.0, size=n_np)
                else:
                    assert cols is not None and c_val is not None
                    X_all = feat_df[cols].values.astype(float)
                    X_picks = X_all[picks]
                    y_picks = np.ones(len(picks), dtype=int)
                    X_np = X_all[np_idx]
                    oof_scores = np.zeros(n_np, dtype=float)

                    for f_i in range(5):
                        te_pos = list(range(bounds[f_i], bounds[f_i + 1]))
                        tr_pos = [p for p in range(n_np) if p < bounds[f_i] or p >= bounds[f_i + 1]]

                        X_tr = np.vstack([X_picks, X_np[tr_pos]])
                        # Every other photo is negative in training
                        y_tr = np.concatenate([y_picks, np.zeros(len(tr_pos), dtype=int)])

                        pipe = Pipeline([
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                            ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=sd)),
                        ])
                        pipe.fit(X_tr, y_tr)
                        oof_scores[te_pos] = pipe.predict_proba(X_np[te_pos])[:, 1]

                auc = float(roc_auc_score(y_np, oof_scores))
                order = np.argsort(-oof_scores, kind="mergesort")
                ranks = np.empty(n_np, dtype=int)
                ranks[order] = np.arange(n_np)
                top30_k = max(1, int(round(0.30 * n_np)))
                r30 = float(np.sum((ranks < top30_k) & (y_np == 1)) / n_rem_keeps)

                per_model_stats[m_label]["auc"].append(auc)
                per_model_stats[m_label]["r30"].append(r30)

        rows: List[Dict[str, Any]] = []
        for m_label, _, _, tier in model_specs:
            aucs = np.array(per_model_stats[m_label]["auc"], dtype=float)
            r30s = np.array(per_model_stats[m_label]["r30"], dtype=float)
            rows.append({
                "model": m_label,
                "tier": tier,
                "valid_seeds": valid_seeds,
                "auc_mean": float(np.mean(aucs)) if len(aucs) else float("nan"),
                "auc_std": float(np.std(aucs)) if len(aucs) else float("nan"),
                "share_auc_gt_05": float(np.mean(aucs > 0.5)) if len(aucs) else float("nan"),
                "r30_mean": float(np.mean(r30s)) if len(r30s) else float("nan"),
                "r30_std": float(np.std(r30s)) if len(r30s) else float("nan"),
            })
        results[k] = rows
    return results


def run_protocol_i_lighter(
    dataset_name: str,
    feat_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """Protocol (i): Chronological block K in {8, 16} with P, P_small, F_full, T (C in {0.01, 0.1}), Q, R."""
    m5_scores_all, _ = run_model_m5(eval_df)
    model_specs: List[Tuple[str, Optional[List[str]], Optional[float], str]] = [
        ("P (C=0.1) [PRIMARY]", P_FEATURES, 0.1, "PRIMARY"),
        ("P (C=0.01) [EXP]", P_FEATURES, 0.01, "EXPLORATORY"),
        ("P_small (C=0.1) [EXP]", P_SMALL_FEATURES, 0.1, "EXPLORATORY"),
        ("P_small (C=0.01) [EXP]", P_SMALL_FEATURES, 0.01, "EXPLORATORY"),
        ("F_full (C=0.1) [EXP]", FIXED_FEATURES, 0.1, "EXPLORATORY"),
        ("F_full (C=0.01) [EXP]", FIXED_FEATURES, 0.01, "EXPLORATORY"),
        ("T (C=0.1) [EXP]", T_FEATURES, 0.1, "EXPLORATORY"),
        ("T (C=0.01) [EXP]", T_FEATURES, 0.01, "EXPLORATORY"),
        ("Q (M5) [EXP]", None, None, "EXPLORATORY"),
        ("R (Random)", None, None, "BASELINE"),
    ]

    out: Dict[int, Dict[str, Any]] = {}
    for k in [8, 16]:
        cut = find_k_keeps_burst_boundary(feat_df, k)
        tr_df = feat_df.iloc[:cut].reset_index(drop=True)
        te_df = feat_df.iloc[cut:].reset_index(drop=True)
        y_tr = tr_df["is_keep"].values
        y_te = te_df["is_keep"].values

        mixed_bursts = 0
        for _, g in te_df.groupby("duplicate_group_id"):
            if (g["is_keep"] == 1).any() and (g["is_keep"] == 0).any():
                mixed_bursts += 1

        rows: List[Dict[str, Any]] = []
        for m_label, cols, c_val, tier in model_specs:
            if m_label.startswith("R "):
                res = evaluate_test_ranking(te_df, y_te, np.zeros(len(te_df)), "R", seed=seed)
            elif m_label.startswith("Q "):
                res = evaluate_test_ranking(te_df, y_te, m5_scores_all[cut:], "Q", seed=seed)
            else:
                assert cols is not None and c_val is not None
                X_tr = tr_df[cols].values.astype(float)
                X_te = te_df[cols].values.astype(float)
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)),
                ])
                pipe.fit(X_tr, y_tr)
                scores = pipe.predict_proba(X_te)[:, 1]
                res = evaluate_test_ranking(te_df, y_te, scores, m_label, seed=seed)
            res["model"] = m_label
            res["tier"] = tier
            rows.append(res)

        out[k] = {
            "train_size": len(tr_df),
            "train_keeps": int(np.sum(y_tr)),
            "test_size": len(te_df),
            "test_keeps": int(np.sum(y_te)),
            "test_keep_rate": float(np.mean(y_te)),
            "test_mixed_bursts": mixed_bursts,
            "models": rows,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Stage 3e — Re-Validation, YOLO-Free Sharpness & Lighter Personalization")
    parser.add_argument("--sam-dir", type=str, default="test_datasets/SAM")
    parser.add_argument("--sam-keeps", type=str, default="test_datasets/SAM_my_keeps")
    parser.add_argument("--sam-output", type=str, default="/tmp/output_sam")
    parser.add_argument("--attire-dir", type=str, default="test_datasets/Attire Show")
    parser.add_argument("--attire-keeps", type=str, default="test_datasets/Attire Show_my_keeps")
    parser.add_argument("--attire-output", type=str, default="/tmp/output_attire_show")
    parser.add_argument("--stage3c-cache", type=str, default="/tmp/stage3c_cache")
    parser.add_argument("--stage3e-cache", type=str, default="/tmp/stage3e_cache")
    parser.add_argument("--contact-sheets-dir", type=str, default=str(Path.home() / "Desktop" / "culling_contact_sheets"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    s3c_cache = Path(args.stage3c_cache)
    s3e_cache = Path(args.stage3e_cache)
    s3e_cache.mkdir(parents=True, exist_ok=True)
    cs_dir = Path(args.contact_sheets_dir)

    sam_out = Path(args.sam_output)
    att_out = Path(args.attire_output)

    # Load strict profile-built components (will ERROR if profile missing or sharpness constant!)
    sam_eval = sort_chronologically(load_components_dataframe(sam_out))
    att_eval = sort_chronologically(load_components_dataframe(att_out))

    sam_keeps = {p.name for p in Path(args.sam_keeps).iterdir() if p.is_file()}
    att_keeps = {p.name for p in Path(args.attire_keeps).iterdir() if p.is_file()}
    sam_eval["in_my_keeps"] = sam_eval["filename"].apply(lambda f: "yes" if f in sam_keeps else "no")
    att_eval["in_my_keeps"] = att_eval["filename"].apply(lambda f: "yes" if f in att_keeps else "no")

    def extract_pipeline_smiles(out_dir: Path, eval_df: pd.DataFrame) -> np.ndarray:
        meta_dir = out_dir / ".internal" / "metadata"
        vals: List[float] = []
        for fn in eval_df["filename"]:
            mp = meta_dir / f"{fn}.json"
            if mp.exists():
                faces = json.loads(mp.read_text()).get("faces", [])
                vals.append(float(faces[0].get("smile_score", np.nan)) if faces else np.nan)
            else:
                vals.append(np.nan)
        return np.array(vals, dtype=float)

    sam_smiles = extract_pipeline_smiles(sam_out, sam_eval)
    att_smiles = extract_pipeline_smiles(att_out, att_eval)

    # Part 0: Re-validation
    part0 = run_part0_revalidation(sam_eval, att_eval, sam_smiles, att_smiles)

    # Load Stage 3c face detections & features (or regenerate if missing)
    landmarker_path = Path("face_landmarker.task")
    if not landmarker_path.exists():
        landmarker_path = Path("models/face_landmarker.task")
    sam_base = load_dataset_dataframe(sam_out)
    att_base = load_dataset_dataframe(att_out)
    _, sam_raw_faces, sam_face_df = extract_or_load_dataset_features(
        "SAM", sam_base, Path(args.sam_dir), Path("models/face_detection_yunet_2023mar.onnx"), landmarker_path, s3c_cache, seed=args.seed
    )
    _, att_raw_faces, att_face_df = extract_or_load_dataset_features(
        "ATTIRE", att_base, Path(args.attire_dir), Path("models/face_detection_yunet_2023mar.onnx"), landmarker_path, s3c_cache, seed=args.seed
    )

    # Part A: Sharpness S0..S4 on grayscale previews
    sam_sharp = load_preview_sharpness_table(sam_eval, sam_out, sam_raw_faces, score_threshold=0.7)
    att_sharp = load_preview_sharpness_table(att_eval, att_out, att_raw_faces, score_threshold=0.7)

    sam_k = (sam_eval["in_my_keeps"] == "yes").values
    att_k = (att_eval["in_my_keeps"] == "yes").values

    part_a_grid: List[Dict[str, Any]] = []
    s0_r03_masks: Dict[str, np.ndarray] = {}
    cand_r03_masks: Dict[str, Dict[str, np.ndarray]] = {"SAM": {}, "ATTIRE": {}}

    for s_col in ["S0", "S1", "S2", "S3", "S4"]:
        for r_val in [0.2, 0.3, 0.4]:
            rej_sam = apply_part_a_reject_rule(sam_eval, sam_sharp[s_col].values, r_val, sam_smiles)
            rej_att = apply_part_a_reject_rule(att_eval, att_sharp[s_col].values, r_val, att_smiles)

            if r_val == 0.3:
                if s_col == "S0":
                    s0_r03_masks["SAM"] = rej_sam
                    s0_r03_masks["ATTIRE"] = rej_att
                cand_r03_masks["SAM"][s_col] = rej_sam
                cand_r03_masks["ATTIRE"][s_col] = rej_att

            sam_k_rej = int(np.sum(rej_sam & sam_k))
            att_k_rej = int(np.sum(rej_att & att_k))
            comb_k_rej = sam_k_rej + att_k_rej

            part_a_grid.append({
                "S": s_col,
                "R": r_val,
                "sam_keeps_rej": sam_k_rej,
                "sam_keeps_pct": sam_k_rej / int(np.sum(sam_k)) * 100.0,
                "sam_pile": int(np.sum(rej_sam)),
                "att_keeps_rej": att_k_rej,
                "att_keeps_pct": att_k_rej / int(np.sum(att_k)) * 100.0,
                "att_pile": int(np.sum(rej_att)),
                "comb_keeps_rej": comb_k_rej,
                "comb_keeps_pct": comb_k_rej / int(np.sum(sam_k) + np.sum(att_k)) * 100.0,
                "comb_pile": int(np.sum(rej_sam) + np.sum(rej_att)),
            })

    # Part A R=0.3 overlap & qualification check
    s0_sam_nk = s0_r03_masks["SAM"] & (~sam_k)
    s0_att_nk = s0_r03_masks["ATTIRE"] & (~att_k)
    s0_total_nk = int(np.sum(s0_sam_nk) + np.sum(s0_att_nk))

    overlap_rows: List[Dict[str, Any]] = []
    qualifiers: List[Dict[str, Any]] = []
    for order_idx, s_col in enumerate(["S1", "S2", "S3", "S4"]):
        rs = cand_r03_masks["SAM"][s_col]
        ra = cand_r03_masks["ATTIRE"][s_col]
        also_sam = int(np.sum(rs & s0_r03_masks["SAM"]))
        also_att = int(np.sum(ra & s0_r03_masks["ATTIRE"]))
        also_sam_nk = int(np.sum(rs & s0_sam_nk))
        also_att_nk = int(np.sum(ra & s0_att_nk))
        new_sam = int(np.sum(rs & (~s0_r03_masks["SAM"])))
        new_att = int(np.sum(ra & (~s0_r03_masks["ATTIRE"])))

        sam_k_pct = float(np.sum(rs & sam_k) / np.sum(sam_k) * 100.0)
        att_k_pct = float(np.sum(ra & att_k) / np.sum(att_k) * 100.0)
        comb_nk_pct = (also_sam_nk + also_att_nk) / s0_total_nk * 100.0 if s0_total_nk > 0 else 100.0
        qual = (sam_k_pct <= 5.0) and (att_k_pct <= 5.0) and (comb_nk_pct >= 70.0)

        rec = {
            "S": s_col,
            "order_idx": order_idx,
            "sam_also": also_sam,
            "sam_s0_total": int(np.sum(s0_r03_masks["SAM"])),
            "sam_new": new_sam,
            "att_also": also_att,
            "att_s0_total": int(np.sum(s0_r03_masks["ATTIRE"])),
            "att_new": new_att,
            "comb_s0_nk_captured": also_sam_nk + also_att_nk,
            "comb_s0_nk_total": s0_total_nk,
            "comb_s0_nk_pct": comb_nk_pct,
            "sam_keeps_pct": sam_k_pct,
            "att_keeps_pct": att_k_pct,
            "total_keeps_rej": int(np.sum(rs & sam_k) + np.sum(ra & att_k)),
            "qualifies": qual,
        }
        overlap_rows.append(rec)
        if qual:
            qualifiers.append(rec)

    if qualifiers:
        qualifiers.sort(key=lambda x: (x["total_keeps_rej"], x["order_idx"]))
        chosen_s = qualifiers[0]["S"]
    else:
        chosen_s = None

    # Contact sheets for chosen candidate (or best-recall fallback note)
    part_a_cs: Dict[str, str] = {}
    target_for_cs = chosen_s if chosen_s is not None else max(overlap_rows, key=lambda x: x["comb_s0_nk_pct"])["S"]
    rs_c = cand_r03_masks["SAM"][target_for_cs]
    ra_c = cand_r03_masks["ATTIRE"][target_for_cs]

    new_items = [
        ("SAM", Path(args.sam_dir), sam_eval.iloc[i]["filename"], f"New reject ({target_for_cs})")
        for i in np.where(rs_c & (~s0_r03_masks["SAM"]))[0]
    ] + [
        ("ATTIRE", Path(args.attire_dir), att_eval.iloc[i]["filename"], f"New reject ({target_for_cs})")
        for i in np.where(ra_c & (~s0_r03_masks["ATTIRE"]))[0]
    ]
    missed_items = [
        ("SAM", Path(args.sam_dir), sam_eval.iloc[i]["filename"], f"Missed S0 reject (by {target_for_cs})")
        for i in np.where((~rs_c) & s0_r03_masks["SAM"])[0]
    ] + [
        ("ATTIRE", Path(args.attire_dir), att_eval.iloc[i]["filename"], f"Missed S0 reject (by {target_for_cs})")
        for i in np.where((~ra_c) & s0_r03_masks["ATTIRE"])[0]
    ]
    p_new = build_part_a_contact_sheet(
        f"Part A ({target_for_cs} at R=0.3): New Rejects Missed by S0",
        new_items,
        cs_dir / f"part_a_{target_for_cs.lower()}_new_rejects.jpg",
    )
    p_missed = build_part_a_contact_sheet(
        f"Part A ({target_for_cs} at R=0.3): S0 Rejects Missed by {target_for_cs}",
        missed_items,
        cs_dir / f"part_a_{target_for_cs.lower()}_missed_s0_rejects.jpg",
    )
    part_a_cs["new_rejects"] = str(p_new)
    part_a_cs["missed_s0"] = str(p_missed)

    # Part B: Lighter personalization
    sam_feat_df = build_part_b_features(sam_eval, sam_face_df, sam_raw_faces, score_threshold=0.7)
    att_feat_df = build_part_b_features(att_eval, att_face_df, att_raw_faces, score_threshold=0.7)

    sam_pi = run_protocol_i_lighter("SAM", sam_feat_df, sam_eval, seed=args.seed)
    att_pi = run_protocol_i_lighter("ATTIRE", att_feat_df, att_eval, seed=args.seed)

    seeds_20 = list(range(20))
    sam_pii = run_protocol_ii_favourites("SAM", sam_feat_df, sam_eval, seeds=seeds_20, ks=[4, 8, 16, 24])
    att_pii = run_protocol_ii_favourites("ATTIRE", att_feat_df, att_eval, seeds=seeds_20, ks=[4, 8, 16, 24])

    summary = {
        "part0": part0,
        "part_a": {
            "grid": part_a_grid,
            "r03_overlap": overlap_rows,
            "chosen_candidate": chosen_s if chosen_s is not None else "none qualifies",
            "contact_sheet_target": target_for_cs,
            "contact_sheets": part_a_cs,
        },
        "part_b": {
            "protocol_i": {"SAM": sam_pi, "ATTIRE": att_pi},
            "protocol_ii": {"SAM": sam_pii, "ATTIRE": att_pii},
        },
    }
    (s3e_cache / "stage3e_summary.json").write_text(json.dumps(summary, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x))

    print("\n=== STAGE 3E COMPLETE ===")
    print("Part 0 summary:", json.dumps(part0, indent=2))
    print("Part A R=0.3 overlap:", json.dumps(overlap_rows, indent=2))
    print("Part A chosen:", summary["part_a"]["chosen_candidate"])
    print("Part A contact sheets:", part_a_cs)
    print(f"Full JSON saved to {s3e_cache / 'stage3e_summary.json'}")


if __name__ == "__main__":
    main()
