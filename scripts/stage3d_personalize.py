#!/usr/bin/env python3
"""
Stage 3d — Personalization Experiment & Closed-Eyes Rule Audit (Offline).

Implements Parts A–D:
  A. YuNet face-detector cutoff comparison (0.5, 0.7, 0.8) + 40-tile contact sheet for [0.5, 0.7).
  B. Fixed 22-feature table per photo at chosen cutoff (0.7) + 768-dim SigLIP embedding of largest face crop.
  C. Within-shoot personalization test for K in {8, 16} keeps (cut at burst boundaries):
     R (Random), Q (M5), F (22 features), E (768-dim face embedding), FE (rank blend),
     X (cross-dataset F), XP (cross-dataset + 3x-weighted K-keep train block).
     Plus top 5 largest standardized weights for F in each case.
  D. Closed-eyes rule check (Rules 1–4) + contact sheet of Rule 3 non-keep rejects.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.candidates import compute_local_percentiles, run_model_m5
from scripts.eval_keeps import sort_chronologically
from scripts.stage3c_expression import (
    crop_and_upscale_face,
    evaluate_single_feature,
    extract_or_load_dataset_features,
    load_dataset_dataframe,
)
from scripts.taste_experiment import to_rank_pct


FIXED_FEATURES: List[str] = [
    # Geometry (3)
    "num_faces",
    "largest_face_height_pct",
    "has_face",
    # MediaPipe mean over faces + max blink (10)
    "mp_smile_mean",
    "mp_jaw_open_mean",
    "mp_eye_squint_mean",
    "mp_brow_raise_mean",
    "mp_brow_down_mean",
    "mp_mouth_frown_mean",
    "mp_gaze_offset_mean",
    "mp_abs_head_yaw_mean",
    "mp_abs_head_pitch_mean",
    "mp_blink_max",
    # SigLIP crop logits mean over faces (7)
    "crop_siglip_smiling_mean",
    "crop_siglip_laughing_mean",
    "crop_siglip_looking_camera_mean",
    "crop_siglip_candid_person_mean",
    "crop_siglip_posed_person_mean",
    "crop_siglip_joyful_moment_mean",
    "crop_siglip_neutral_mean",
    # Technical (2)
    "local_sharpness_pct",
    "mean_brightness",
]

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "num_faces": "Number of detected faces",
    "largest_face_height_pct": "Size of largest face (% of frame height)",
    "has_face": "Whether a face is detected (0/1)",
    "mp_smile_mean": "MediaPipe smile intensity (mean across faces)",
    "mp_jaw_open_mean": "MediaPipe mouth/jaw open (mean across faces)",
    "mp_eye_squint_mean": "MediaPipe eye squint (mean across faces)",
    "mp_brow_raise_mean": "MediaPipe inner brow raise (mean across faces)",
    "mp_brow_down_mean": "MediaPipe brow furrow/down (mean across faces)",
    "mp_mouth_frown_mean": "MediaPipe mouth frown (mean across faces)",
    "mp_gaze_offset_mean": "MediaPipe gaze off-camera offset (mean across faces)",
    "mp_abs_head_yaw_mean": "Head turn left/right |yaw| (mean across faces)",
    "mp_abs_head_pitch_mean": "Head tilt up/down |pitch| (mean across faces)",
    "mp_blink_max": "Strongest eye blink across faces",
    "crop_siglip_smiling_mean": "SigLIP 'person smiling' score (mean across face crops)",
    "crop_siglip_laughing_mean": "SigLIP 'person laughing' score (mean across face crops)",
    "crop_siglip_looking_camera_mean": "SigLIP 'looking at camera' score (mean across face crops)",
    "crop_siglip_candid_person_mean": "SigLIP 'candid photo' score (mean across face crops)",
    "crop_siglip_posed_person_mean": "SigLIP 'posed photo' score (mean across face crops)",
    "crop_siglip_joyful_moment_mean": "SigLIP 'joyful moment' score (mean across face crops)",
    "crop_siglip_neutral_mean": "SigLIP 'neutral expression' score (mean across face crops)",
    "local_sharpness_pct": "Subject sharpness percentile vs 41-photo local window",
    "mean_brightness": "Overall frame mean brightness",
}


def ensure_full_eval_components(output_dir: Path, keeps_dir: Path) -> pd.DataFrame:
    """
    Rebuilds eval_components.csv cleanly from classification.csv, profiling/manual_review.csv,
    final_export.csv, .internal/metadata/*.json, and preview grayscale brightness so all
    M5 and Part B technical columns contain real pipeline values.
    """
    class_csv = output_dir / "classification.csv"
    manual_csv = output_dir / "profiling" / "manual_review.csv"
    export_csv = output_dir / "final_export.csv"
    if not (class_csv.exists() and manual_csv.exists() and export_csv.exists()):
        return pd.read_csv(output_dir / "eval_components.csv", dtype={"duplicate_group_id": str})

    keeps = {p.name for p in keeps_dir.iterdir() if p.is_file()}
    df_c = pd.read_csv(class_csv, dtype={"duplicate_group_id": str})
    df_m = pd.read_csv(manual_csv, dtype={"duplicate_group_id": str})
    df_f = pd.read_csv(export_csv, dtype={"Duplicate Group": str})

    df = df_c.merge(df_m.drop(columns=["duplicate_group_id"]), on="filename", how="left")
    exp_map = df_f.set_index("Filename")
    prev_dir = output_dir / ".internal" / "previews"
    meta_dir = output_dir / ".internal" / "metadata"

    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        fn = r["filename"]
        stem = Path(fn).stem
        prevs = sorted(prev_dir.glob(f"{stem}_*.jpg"))
        mean_br = float(cv2.imread(str(prevs[-1]), cv2.IMREAD_GRAYSCALE).mean()) if prevs else 100.0
        meta = json.loads((meta_dir / f"{fn}.json").read_text())
        faces = meta.get("faces", [])
        fc_count = len(faces)
        fc_conf = float(faces[0].get("confidence", 0.0)) if faces else 0.0
        smile = float(faces[0].get("smile_score", np.nan)) if faces else np.nan
        eye_state = str(exp_map.loc[fn, "Eye State"]) if fn in exp_map.index else ""
        if eye_state == "nan":
            eye_state = ""

        ss = float(r["subject_sharpness"]) if pd.notna(r["subject_sharpness"]) else 0.0
        sv = float(r["subject_visibility_score"]) if pd.notna(r["subject_visibility_score"]) else 0.0
        fs = float(r["face_sharpness"]) if pd.notna(r["face_sharpness"]) else 0.0
        ln = float(r["luminance_noise"]) if pd.notna(r["luminance_noise"]) else 0.0
        edit_s = float(r["editability_score"]) if pd.notna(r["editability_score"]) else 85.0

        term_ss = min(ss, 150.0) * 0.3
        term_sv = sv * 30.0
        term_fc = fc_conf * 15.0
        term_fs = min(fs, 100.0) * 0.1
        pen_noise = ln * 3.0
        pen_edit = (max(0.0, 85.0 - edit_s) ** 1.2) * 0.15

        pen_expr = 0.0
        if eye_state == "Both Eyes Closed":
            pen_expr += 15.0
        elif eye_state == "One Eye Closed":
            pen_expr += 10.0
        elif eye_state == "Mid Blink":
            pen_expr += 20.0
        etype = str(r.get("expression_type", ""))
        if etype == "Unknown":
            pen_expr += 2.0
        elif etype == "Mouth Open":
            pen_expr += 5.0
        fvs = r.get("face_visibility_score")
        if pd.notna(fvs):
            if float(fvs) < 70.0:
                pen_expr += 10.0
            elif float(fvs) < 90.0:
                pen_expr += 5.0

        c_score = float(r["classification_score"])
        pen_ue = max(0.0, (term_ss + term_sv + term_fc + term_fs - pen_noise - pen_expr - pen_edit) - c_score)

        rows.append({
            "filename": fn,
            "classification": r["classification"],
            "classification_score": c_score,
            "final_score": c_score,
            "term_ss": term_ss,
            "term_sv": term_sv,
            "term_fc": term_fc,
            "term_fs": term_fs,
            "penalty_noise": pen_noise,
            "penalty_ue": round(pen_ue, 4),
            "penalty_expr": pen_expr,
            "penalty_edit": round(pen_edit, 4),
            "is_best_frame": exp_map.loc[fn, "Best Frame"] if fn in exp_map.index else "Yes",
            "subject_sharpness": ss,
            "face_sharpness": fs,
            "luminance_noise": ln,
            "subject_visibility_score": sv,
            "editability_score": edit_s,
            "in_my_keeps": "yes" if fn in keeps else "no",
            "face_count": fc_count,
            "face_confidence": fc_conf,
            "pipeline_smile": smile,
            "eye_state": eye_state,
            "duplicate_group_id": str(r["duplicate_group_id"]),
            "mean_brightness": mean_br,
            "average_brightness": mean_br,
        })

    out_df = sort_chronologically(pd.DataFrame(rows))
    out_df.to_csv(output_dir / "eval_components.csv", index=False)
    return out_df


def run_part_a_cutoff_audit(
    datasets: List[Tuple[str, pd.DataFrame, List[Dict[str, Any]], Path]],
    contact_sheet_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Part A: Compares YuNet score cutoffs 0.5, 0.7, 0.8 and creates a 40-tile contact sheet
    for random detections with score in [0.5, 0.7).
    """
    audit_results: Dict[str, Any] = {}
    mid_detections: List[Tuple[str, Path, str, List[float], float, int]] = []

    for dname, base_df, raw_faces, img_dir in datasets:
        keeps = base_df["is_keep"].values
        th_rows = []
        for th in [0.5, 0.7, 0.8]:
            n_faces = 0
            n_photos = 0
            n_keeps = 0
            for idx, rec in enumerate(raw_faces):
                kept = [f for f in rec["faces"] if f["score"] >= th]
                n_faces += len(kept)
                if kept:
                    n_photos += 1
                    if keeps[idx] == 1:
                        n_keeps += 1
            th_rows.append({
                "threshold": th,
                "num_faces": n_faces,
                "photos_with_face": n_photos,
                "total_photos": len(raw_faces),
                "keeps_with_face": n_keeps,
                "total_keeps": int(keeps.sum()),
            })
        audit_results[dname] = th_rows

        for idx, rec in enumerate(raw_faces):
            for f in rec["faces"]:
                if 0.5 <= f["score"] < 0.7:
                    mid_detections.append((dname, img_dir, rec["filename"], f["box"], f["score"], int(keeps[idx])))

    rng = np.random.RandomState(seed)
    n_sample = min(40, len(mid_detections))
    sel_idx = rng.choice(len(mid_detections), size=n_sample, replace=False) if n_sample > 0 else []
    sel = [mid_detections[int(i)] for i in sel_idx]

    contact_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    cols = 8
    rows = max(1, math.ceil(len(sel) / cols))
    tw, th_sz = 160, 160
    pad, label_h, header_h = 8, 32, 36
    cw, ch = tw + 2 * pad, th_sz + label_h + 2 * pad
    sheet = Image.new("RGB", (cols * cw + 2 * pad, header_h + rows * ch + 2 * pad), (24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text(
        (12, 12),
        f"40 Random YuNet Detections in [0.5, 0.7) (from {len(mid_detections)} total; green=keep)",
        fill=(255, 255, 255),
        font=font,
    )

    by_path: Dict[Path, np.ndarray] = {}
    for _, img_dir, fn, _, _, _ in sel:
        p = img_dir / fn
        if p not in by_path:
            by_path[p] = cv2.imread(str(p))

    for k, (dname, img_dir, fn, box, score, is_k) in enumerate(sel):
        r_idx, c_idx = k // cols, k % cols
        x0, y0 = pad + c_idx * cw, header_h + pad + r_idx * ch
        img = by_path[img_dir / fn]
        crop = crop_and_upscale_face(img, box, margin_ratio=0.30, min_short_side=128)
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        pil.thumbnail((tw, th_sz), Image.Resampling.LANCZOS)
        thumb = Image.new("RGB", (tw, th_sz), (12, 12, 14))
        thumb.paste(pil, ((tw - pil.width) // 2, (th_sz - pil.height) // 2))
        border_c = (40, 200, 80) if is_k else (90, 95, 105)
        draw.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=(34, 36, 40), outline=border_c)
        sheet.paste(thumb, (x0 + pad, y0 + pad))
        short_fn = fn if len(fn) <= 22 else f"...{fn[-19:]}"
        draw.text((x0 + pad, y0 + pad + th_sz + 4), f"{score:.3f} {short_fn}", fill=(255, 255, 255), font=font)
        draw.text((x0 + pad, y0 + pad + th_sz + 17), f"{dname} (keep={is_k})", fill=(180, 220, 180) if is_k else (180, 180, 180), font=font)

    sheet.save(contact_sheet_path, "JPEG", quality=90)
    return {"by_dataset": audit_results, "total_05_to_07": len(mid_detections), "contact_sheet": str(contact_sheet_path)}


def build_part_b_features(
    eval_df: pd.DataFrame,
    face_df: pd.DataFrame,
    raw_faces: List[Dict[str, Any]],
    score_threshold: float = 0.7,
) -> pd.DataFrame:
    """
    Part B: Constructs the fixed 22-feature DataFrame at YuNet threshold=0.7.
    Missing face features stay NaN; has_face = 1/0.
    """
    n = len(eval_df)
    ff = face_df[face_df["yunet_score"] >= score_threshold].copy()
    if not ff.empty:
        ff["mp_abs_head_yaw"] = np.abs(ff["mp_head_yaw"])
        ff["mp_abs_head_pitch"] = np.abs(ff["mp_head_pitch"])
    faces_by_photo = {idx: g for idx, g in ff.groupby("photo_idx")} if not ff.empty else {}

    raw_ss = eval_df["subject_sharpness"].values.astype(float)
    local_ss_pct = compute_local_percentiles(raw_ss, window_before=20, window_after=20)
    mean_br = eval_df.get("mean_brightness", eval_df.get("average_brightness", pd.Series(100.0, index=eval_df.index))).values.astype(float)

    rows: List[Dict[str, Any]] = []
    for p_idx in range(n):
        r = eval_df.iloc[p_idx]
        kept_raw = sorted([f for f in raw_faces[p_idx]["faces"] if f["score"] >= score_threshold], key=lambda x: x["area"], reverse=True)
        n_faces = len(kept_raw)
        has_face = 1 if n_faces > 0 else 0
        largest_h = float(kept_raw[0]["height_pct"]) if n_faces > 0 else np.nan

        p_faces = faces_by_photo.get(p_idx)
        rec: Dict[str, Any] = {
            "filename": r["filename"],
            "is_keep": 1 if str(r["in_my_keeps"]).lower() in {"yes", "1", "true"} else 0,
            "duplicate_group_id": str(r["duplicate_group_id"]),
            "num_faces": n_faces,
            "largest_face_height_pct": largest_h,
            "has_face": has_face,
            "local_sharpness_pct": float(local_ss_pct[p_idx]) if not np.isnan(raw_ss[p_idx]) else np.nan,
            "mean_brightness": float(mean_br[p_idx]),
        }

        def mean_or_nan(col: str) -> float:
            if p_faces is None or col not in p_faces.columns:
                return float("nan")
            vals = p_faces[col].dropna().values
            return float(np.mean(vals)) if len(vals) > 0 else float("nan")

        def max_or_nan(col: str) -> float:
            if p_faces is None or col not in p_faces.columns:
                return float("nan")
            vals = p_faces[col].dropna().values
            return float(np.max(vals)) if len(vals) > 0 else float("nan")

        rec["mp_smile_mean"] = mean_or_nan("mp_smile")
        rec["mp_jaw_open_mean"] = mean_or_nan("mp_jaw_open")
        rec["mp_eye_squint_mean"] = mean_or_nan("mp_eye_squint")
        rec["mp_brow_raise_mean"] = mean_or_nan("mp_brow_raise")
        rec["mp_brow_down_mean"] = mean_or_nan("mp_brow_down")
        rec["mp_mouth_frown_mean"] = mean_or_nan("mp_mouth_frown")
        rec["mp_gaze_offset_mean"] = mean_or_nan("mp_gaze_offset")
        rec["mp_abs_head_yaw_mean"] = mean_or_nan("mp_abs_head_yaw")
        rec["mp_abs_head_pitch_mean"] = mean_or_nan("mp_abs_head_pitch")
        rec["mp_blink_max"] = max_or_nan("mp_blink")

        for slug in ["smiling", "laughing", "looking_camera", "candid_person", "posed_person", "joyful_moment", "neutral"]:
            rec[f"crop_siglip_{slug}_mean"] = mean_or_nan(f"crop_siglip_{slug}")

        rows.append(rec)

    return pd.DataFrame(rows)


def extract_or_load_largest_face_embeddings(
    slug: str,
    raw_faces: List[Dict[str, Any]],
    image_dir: Path,
    cache_path: Path,
    score_threshold: float = 0.7,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes (or loads cached) L2-normalized 768-dim SigLIP embeddings for the LARGEST face crop
    (at YuNet >= score_threshold) per photo from original full-res JPEGs.
    Returns (embeddings [N, 768], has_face_mask [N]).
    """
    filenames = [r["filename"] for r in raw_faces]
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if list(data["filenames"]) == filenames and float(data["score_threshold"]) == score_threshold:
            return data["embeddings"].astype(np.float32), data["has_face"].astype(bool)

    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to("cpu")
    model.eval()

    crop_indices: List[int] = []
    crop_pils: List[Image.Image] = []
    has_face = np.zeros(len(raw_faces), dtype=bool)

    print(f"[{slug.upper()}] Extracting largest-face SigLIP embeddings (cutoff={score_threshold})...")
    for idx, rec in enumerate(raw_faces):
        kept = sorted([f for f in rec["faces"] if f["score"] >= score_threshold], key=lambda x: x["area"], reverse=True)
        if not kept:
            continue
        has_face[idx] = True
        crop_indices.append(idx)
        img = cv2.imread(str(image_dir / rec["filename"]))
        crop = crop_and_upscale_face(img, kept[0]["box"], margin_ratio=0.30, min_short_side=256)
        crop_pils.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

    embs = np.zeros((len(raw_faces), 768), dtype=np.float32)
    valid_feats: List[np.ndarray] = []
    for i in range(0, len(crop_pils), batch_size):
        batch = crop_pils[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        with torch.no_grad():
            out = model.get_image_features(**inputs)
            feat = out.pooler_output if hasattr(out, "pooler_output") else out
            feat = feat / feat.norm(dim=-1, keepdim=True)
            valid_feats.append(feat.cpu().numpy())

    if valid_feats:
        stacked = np.vstack(valid_feats).astype(np.float32)
        for pos, row_idx in enumerate(crop_indices):
            embs[row_idx] = stacked[pos]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        embeddings=embs,
        has_face=has_face,
        filenames=np.array(filenames, dtype=object),
        score_threshold=np.array(score_threshold),
    )
    return embs, has_face


def find_k_keeps_burst_boundary(
    df: pd.DataFrame,
    k: int,
    keep_col: str = "is_keep",
    group_col: str = "duplicate_group_id",
) -> int:
    """
    Finds the earliest cut index `cut` (training = [0:cut], test = [cut:n])
    such that:
      1) Training block contains at least `k` keeps
      2) `cut` does not split any burst (`duplicate_group_id`)
    """
    n = len(df)
    y = df[keep_col].values
    if int(np.sum(y)) < k:
        raise ValueError(f"Dataset only has {int(np.sum(y))} keeps (< K={k})")

    group_spans: Dict[str, List[int]] = {}
    for idx, gid in enumerate(df[group_col]):
        g = str(gid)
        if g not in group_spans:
            group_spans[g] = [idx, idx]
        else:
            group_spans[g][1] = idx

    valid_cuts = set()
    for c in range(1, n + 1):
        if not any(mn < c <= mx for mn, mx in group_spans.values()):
            valid_cuts.add(c)

    cum = np.cumsum(y)
    cut = int(np.where(cum >= k)[0][0]) + 1
    while cut not in valid_cuts and cut < n:
        cut += 1
    return cut


def evaluate_test_ranking(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    scores: np.ndarray,
    model_name: str,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes all Part C evaluation metrics on the test slice."""
    n_total = len(test_df)
    n_keeps = int(np.sum(y_test))
    keep_rate = (n_keeps / n_total) if n_total > 0 else 0.0

    if model_name == "R":
        rng = np.random.RandomState(seed)
        rnd_scores = rng.uniform(0.0, 1.0, size=n_total)
        base = evaluate_single_feature(test_df, y_test, rnd_scores, n_bootstraps=n_bootstraps, seed=seed)
        top15_k = max(1, int(round(0.15 * n_total)))
        return {
            "model": "R",
            "auc": 0.500,
            "auc_ci_lo": base["auc_ci_lo"],
            "auc_ci_hi": base["auc_ci_hi"],
            "k_top30": round(0.30 * n_keeps, 1),
            "recall_top30": 0.300,
            "k_top20": round(0.20 * n_keeps, 1),
            "recall_top20": 0.200,
            "k_top15": round(top15_k * keep_rate, 1),
            "top15_k": top15_k,
            "precision_top15": keep_rate,
            "keep_rate": keep_rate,
            "pair_acc": 0.500,
            "n_pairs": base["n_pairs"],
            "pair_ci_lo": base["pair_ci_lo"],
            "pair_ci_hi": base["pair_ci_hi"],
        }

    base = evaluate_single_feature(test_df, y_test, scores, n_bootstraps=n_bootstraps, seed=seed)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n_total, dtype=int)
    ranks[order] = np.arange(n_total)

    top30_k = max(1, int(round(0.30 * n_total)))
    top20_k = max(1, int(round(0.20 * n_total)))
    top15_k = max(1, int(round(0.15 * n_total)))

    k_top30 = int(np.sum((ranks < top30_k) & (y_test == 1)))
    k_top20 = int(np.sum((ranks < top20_k) & (y_test == 1)))
    k_top15 = int(np.sum((ranks < top15_k) & (y_test == 1)))

    return {
        "model": model_name,
        "auc": base["auc"],
        "auc_ci_lo": base["auc_ci_lo"],
        "auc_ci_hi": base["auc_ci_hi"],
        "k_top30": k_top30,
        "recall_top30": (k_top30 / n_keeps) if n_keeps > 0 else 0.0,
        "k_top20": k_top20,
        "recall_top20": (k_top20 / n_keeps) if n_keeps > 0 else 0.0,
        "k_top15": k_top15,
        "top15_k": top15_k,
        "precision_top15": (k_top15 / top15_k) if top15_k > 0 else 0.0,
        "keep_rate": keep_rate,
        "pair_acc": base["pair_acc"],
        "n_pairs": base["n_pairs"],
        "pair_ci_lo": base["pair_ci_lo"],
        "pair_ci_hi": base["pair_ci_hi"],
    }


def run_part_c_personalization(
    target_name: str,
    target_feat_df: pd.DataFrame,
    target_eval_df: pd.DataFrame,
    target_embs: np.ndarray,
    target_has_face: np.ndarray,
    other_feat_df: pd.DataFrame,
    seed: int = 42,
) -> Dict[int, Dict[str, Any]]:
    """Runs Part C personalization for K in {8, 16} on target dataset."""
    m5_scores_all, _ = run_model_m5(target_eval_df)
    X_other = other_feat_df[FIXED_FEATURES].values.astype(float)
    y_other = other_feat_df["is_keep"].values

    results: Dict[int, Dict[str, Any]] = {}
    for k in [8, 16]:
        cut = find_k_keeps_burst_boundary(target_feat_df, k)
        tr_df = target_feat_df.iloc[:cut].reset_index(drop=True)
        te_df = target_feat_df.iloc[cut:].reset_index(drop=True)

        X_tr = tr_df[FIXED_FEATURES].values.astype(float)
        y_tr = tr_df["is_keep"].values
        X_te = te_df[FIXED_FEATURES].values.astype(float)
        y_te = te_df["is_keep"].values

        # Mixed test bursts count
        mixed_bursts = 0
        for _, g in te_df.groupby("duplicate_group_id"):
            if (g["is_keep"] == 1).any() and (g["is_keep"] == 0).any():
                mixed_bursts += 1

        # Q: M5 baseline
        q_scores = m5_scores_all[cut:]

        # F: Logistic regression on 22 fixed features
        pipe_f = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)),
        ])
        pipe_f.fit(X_tr, y_tr)
        f_scores = pipe_f.predict_proba(X_te)[:, 1]
        coefs = pipe_f.named_steps["clf"].coef_[0]
        top5_idx = np.argsort(-np.abs(coefs))[:5]
        top5_weights = [
            {
                "feature": FIXED_FEATURES[int(i)],
                "description": FEATURE_DESCRIPTIONS[FIXED_FEATURES[int(i)]],
                "weight": float(coefs[int(i)]),
            }
            for i in top5_idx
        ]

        # E: Logistic regression on largest-face SigLIP embedding
        tr_embs = target_embs[:cut].copy()
        te_embs = target_embs[cut:].copy()
        tr_hf = target_has_face[:cut]
        te_hf = target_has_face[cut:]
        mean_emb = np.mean(tr_embs[tr_hf], axis=0) if np.any(tr_hf) else np.zeros(768, dtype=np.float32)
        tr_embs[~tr_hf] = mean_emb
        te_embs[~te_hf] = mean_emb

        clf_e = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)
        clf_e.fit(tr_embs, y_tr)
        e_scores = clf_e.predict_proba(te_embs)[:, 1]

        # FE: Average rank percentile of F and E within test set
        fe_scores = 0.5 * to_rank_pct(f_scores) + 0.5 * to_rank_pct(e_scores)

        # X: F trained on OTHER dataset entirely
        pipe_x = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)),
        ])
        pipe_x.fit(X_other, y_other)
        x_scores = pipe_x.predict_proba(X_te)[:, 1]

        # XP: F trained on OTHER dataset (weight 1) + train block of this dataset (weight 3)
        X_comb = np.vstack([X_other, X_tr])
        y_comb = np.concatenate([y_other, y_tr])
        sw = np.concatenate([np.ones(len(y_other), dtype=float), np.full(len(y_tr), 3.0, dtype=float)])
        pipe_xp = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)),
        ])
        pipe_xp.fit(X_comb, y_comb, clf__sample_weight=sw)
        xp_scores = pipe_xp.predict_proba(X_te)[:, 1]

        model_rows = [
            evaluate_test_ranking(te_df, y_te, np.zeros(len(te_df)), "R", seed=seed),
            evaluate_test_ranking(te_df, y_te, q_scores, "Q", seed=seed),
            evaluate_test_ranking(te_df, y_te, f_scores, "F", seed=seed),
            evaluate_test_ranking(te_df, y_te, e_scores, "E", seed=seed),
            evaluate_test_ranking(te_df, y_te, fe_scores, "FE", seed=seed),
            evaluate_test_ranking(te_df, y_te, x_scores, "X", seed=seed),
            evaluate_test_ranking(te_df, y_te, xp_scores, "XP", seed=seed),
        ]

        results[k] = {
            "train_size": len(tr_df),
            "train_keeps": int(np.sum(y_tr)),
            "test_size": len(te_df),
            "test_keeps": int(np.sum(y_te)),
            "test_keep_rate": float(np.mean(y_te)),
            "test_mixed_bursts": mixed_bursts,
            "models": model_rows,
            "top5_weights": top5_weights,
        }

    return results


def evaluate_closed_eyes_rules(
    eval_df: pd.DataFrame,
    face_df: pd.DataFrame,
    yunet_threshold: float = 0.7,
) -> Dict[str, Any]:
    """
    Part D: Evaluates Rules 1–4 and returns rejected keep/non-keep counts & filenames.
      Rule 1: Existing pipeline 'Both Eyes Closed' AND face_count > 0.
      Rule 2: Rule 1 AND pipeline_smile < 0.4.
      Rule 3: Rule 2 AND face_count == 1 (group photos never rejected).
      Rule 4: Any YuNet (>= yunet_threshold) face with mp_blink > 0.6.
    """
    ff_th = face_df[face_df["yunet_score"] >= yunet_threshold]
    blink_gt06_fns = set(ff_th[ff_th["mp_blink"] > 0.6]["filename"].unique())

    rules: Dict[str, Dict[str, List[str]]] = {
        "rule1": {"keeps": [], "non_keeps": []},
        "rule2": {"keeps": [], "non_keeps": []},
        "rule3": {"keeps": [], "non_keeps": []},
        "rule4": {"keeps": [], "non_keeps": []},
    }

    for _, r in eval_df.iterrows():
        fn = str(r["filename"])
        is_k = str(r["in_my_keeps"]).lower() in {"yes", "1", "true"}
        bucket = "keeps" if is_k else "non_keeps"

        eye_state = str(r.get("eye_state", ""))
        fc = int(r.get("face_count", 0) or 0)
        smile = r.get("pipeline_smile", np.nan)
        smile_ok = bool(pd.notna(smile) and float(smile) < 0.4)

        r1 = (eye_state == "Both Eyes Closed") and (fc > 0)
        r2 = r1 and smile_ok
        r3 = r2 and (fc == 1)
        r4 = fn in blink_gt06_fns

        if r1:
            rules["rule1"][bucket].append(fn)
        if r2:
            rules["rule2"][bucket].append(fn)
        if r3:
            rules["rule3"][bucket].append(fn)
        if r4:
            rules["rule4"][bucket].append(fn)

    return rules


def build_rule3_contact_sheet(
    rejects: List[Tuple[str, Path, str]],
    out_path: Path,
    max_items: int = 24,
) -> Path:
    """Saves contact sheet of NON-keeps rejected by Rule 3 (up to 24)."""
    items = rejects[:max_items]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    pad, header_h, label_h = 10, 40, 28
    tw, th = 260, 220

    if not items:
        img = Image.new("RGB", (800, 120), (24, 25, 28))
        draw = ImageDraw.Draw(img)
        draw.text((16, 20), "Rule 3 Non-Keep Rejects: 0 photos matched.", fill=(255, 255, 255), font=font)
        img.save(out_path, "JPEG", quality=90)
        return out_path

    cols = min(6, len(items))
    rows = math.ceil(len(items) / cols)
    cw, ch = tw + 2 * pad, th + label_h + 2 * pad
    sheet = Image.new("RGB", (cols * cw + 2 * pad, header_h + rows * ch + 2 * pad), (24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 12),
        f"Rule 3 Rejected Non-Keeps (Both Eyes Closed, Smile < 0.4, Single Face): {len(items)} photos",
        fill=(255, 255, 255),
        font=font,
    )

    for idx, (dname, img_dir, fn) in enumerate(items):
        r, c = idx // cols, idx % cols
        x0, y0 = pad + c * cw, header_h + pad + r * ch
        bgr = cv2.imread(str(img_dir / fn))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        pil.thumbnail((tw, th), Image.Resampling.LANCZOS)
        thumb = Image.new("RGB", (tw, th), (12, 12, 14))
        thumb.paste(pil, ((tw - pil.width) // 2, (th - pil.height) // 2))
        draw.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=(35, 37, 42), outline=(220, 80, 80))
        sheet.paste(thumb, (x0 + pad, y0 + pad))
        draw.text((x0 + pad, y0 + pad + th + 6), f"[{dname}] {fn}", fill=(240, 240, 240), font=font)

    sheet.save(out_path, "JPEG", quality=90)
    return out_path


def format_part_c_markdown(dataset_name: str, res_dict: Dict[int, Dict[str, Any]]) -> str:
    lines: List[str] = []
    for k in [8, 16]:
        info = res_dict[k]
        lines.append(
            f"### {dataset_name} — K = {k} Keeps "
            f"(Train: {info['train_size']} photos / {info['train_keeps']} keeps | "
            f"Test: {info['test_size']} photos / {info['test_keeps']} keeps "
            f"[{info['test_keep_rate']*100:.1f}%] | {info['test_mixed_bursts']} mixed test bursts)\n"
        )
        lines.append("| Model | AUC [95% Burst CI] | Top 30% Recall (vs 0.300 rnd) | Top 20% Recall (vs 0.200 rnd) | Top 15% Precision (vs Keep Rate) | Within-Burst Pair Acc [95% CI] (Pairs) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for m in info["models"]:
            auc_s = f"{m['auc']:.3f} [{m['auc_ci_lo']:.3f}, {m['auc_ci_hi']:.3f}]"
            r30_s = f"{m['k_top30']}/{info['test_keeps']} ({m['recall_top30']:.3f})"
            r20_s = f"{m['k_top20']}/{info['test_keeps']} ({m['recall_top20']:.3f})"
            p15_s = f"{m['k_top15']}/{m['top15_k']} ({m['precision_top15']*100:.1f}% vs {m['keep_rate']*100:.1f}%)"
            pair_s = f"{m['pair_acc']:.3f} [{m['pair_ci_lo']:.3f}, {m['pair_ci_hi']:.3f}] ({m['n_pairs']})" if m["n_pairs"] > 0 else "N/A"
            lines.append(f"| **{m['model']}** | {auc_s} | {r30_s} | {r20_s} | {p15_s} | {pair_s} |")
        lines.append("\n**Top 5 Standardized Weights for Model F:**")
        for w in info["top5_weights"]:
            sign = "+" if w["weight"] >= 0 else ""
            lines.append(f"- `{w['feature']}` ({sign}{w['weight']:.3f}): {w['description']}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Stage 3d — Personalization & Closed-Eyes Rule Audit")
    parser.add_argument("--sam-dir", type=str, default="test_datasets/SAM")
    parser.add_argument("--sam-keeps", type=str, default="test_datasets/SAM_my_keeps")
    parser.add_argument("--sam-output", type=str, default="/tmp/output_sam")
    parser.add_argument("--attire-dir", type=str, default="test_datasets/Attire Show")
    parser.add_argument("--attire-keeps", type=str, default="test_datasets/Attire Show_my_keeps")
    parser.add_argument("--attire-output", type=str, default="/tmp/output_attire_show")
    parser.add_argument("--yunet-model", type=str, default="models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--landmarker-model", type=str, default="face_landmarker.task")
    parser.add_argument("--stage3c-cache", type=str, default="/tmp/stage3c_cache")
    parser.add_argument("--stage3d-cache", type=str, default="/tmp/stage3d_cache")
    parser.add_argument("--contact-sheets-dir", type=str, default=str(Path.home() / "Desktop" / "culling_contact_sheets"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sam_eval = ensure_full_eval_components(Path(args.sam_output), Path(args.sam_keeps))
    att_eval = ensure_full_eval_components(Path(args.attire_output), Path(args.attire_keeps))

    landmarker_path = Path(args.landmarker_model)
    if not landmarker_path.exists():
        landmarker_path = Path("models/face_landmarker.task")

    s3c_cache = Path(args.stage3c_cache)
    s3d_cache = Path(args.stage3d_cache)
    s3d_cache.mkdir(parents=True, exist_ok=True)
    cs_dir = Path(args.contact_sheets_dir)

    sam_base = load_dataset_dataframe(Path(args.sam_output))
    att_base = load_dataset_dataframe(Path(args.attire_output))

    _, sam_raw_faces, sam_face_df = extract_or_load_dataset_features(
        "SAM", sam_base, Path(args.sam_dir), Path(args.yunet_model), landmarker_path, s3c_cache, seed=args.seed
    )
    _, att_raw_faces, att_face_df = extract_or_load_dataset_features(
        "ATTIRE", att_base, Path(args.attire_dir), Path(args.yunet_model), landmarker_path, s3c_cache, seed=args.seed
    )

    # Part A: Cutoff Audit (0.5, 0.7, 0.8) + [0.5, 0.7) contact sheet
    part_a = run_part_a_cutoff_audit(
        [
            ("SAM", sam_base, sam_raw_faces, Path(args.sam_dir)),
            ("ATTIRE", att_base, att_raw_faces, Path(args.attire_dir)),
        ],
        cs_dir / "yunet_05_to_07_detections.jpg",
        seed=args.seed,
    )

    chosen_thresh = 0.7
    # Part B: Fixed features + largest-face SigLIP embeddings
    sam_feat_df = build_part_b_features(sam_eval, sam_face_df, sam_raw_faces, score_threshold=chosen_thresh)
    att_feat_df = build_part_b_features(att_eval, att_face_df, att_raw_faces, score_threshold=chosen_thresh)

    sam_embs, sam_hf = extract_or_load_largest_face_embeddings(
        "sam", sam_raw_faces, Path(args.sam_dir), s3d_cache / "sam_largest_face_emb.npz", score_threshold=chosen_thresh
    )
    att_embs, att_hf = extract_or_load_largest_face_embeddings(
        "attire", att_raw_faces, Path(args.attire_dir), s3d_cache / "attire_largest_face_emb.npz", score_threshold=chosen_thresh
    )

    # Part C: Personalization Test
    sam_part_c = run_part_c_personalization("SAM", sam_feat_df, sam_eval, sam_embs, sam_hf, att_feat_df, seed=args.seed)
    att_part_c = run_part_c_personalization("ATTIRE", att_feat_df, att_eval, att_embs, att_hf, sam_feat_df, seed=args.seed)

    # Part D: Closed-eyes Rules Check
    sam_part_d = evaluate_closed_eyes_rules(sam_eval, sam_face_df, yunet_threshold=chosen_thresh)
    att_part_d = evaluate_closed_eyes_rules(att_eval, att_face_df, yunet_threshold=chosen_thresh)

    rule3_non_keeps = [("SAM", Path(args.sam_dir), fn) for fn in sam_part_d["rule3"]["non_keeps"]] + [
        ("ATTIRE", Path(args.attire_dir), fn) for fn in att_part_d["rule3"]["non_keeps"]
    ]
    rule3_cs = build_rule3_contact_sheet(rule3_non_keeps, cs_dir / "rule3_closed_eyes_non_keeps.jpg")

    md_report = "\n".join([
        format_part_c_markdown("SAM", sam_part_c),
        format_part_c_markdown("ATTIRE", att_part_c),
    ])
    (s3d_cache / "part_c_tables.md").write_text(md_report)

    summary = {
        "part_a": part_a,
        "part_b_features": FIXED_FEATURES,
        "part_c": {"SAM": sam_part_c, "ATTIRE": att_part_c},
        "part_d": {"SAM": sam_part_d, "ATTIRE": att_part_d, "rule3_contact_sheet": str(rule3_cs)},
    }
    (s3d_cache / "stage3d_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== STAGE 3D COMPLETE ===")
    print("Part A contact sheet:", part_a["contact_sheet"])
    print("Part D Rule 3 contact sheet:", rule3_cs)
    print("\n" + md_report)
    print("Part D SAM:", json.dumps(sam_part_d, indent=2))
    print("Part D ATTIRE:", json.dumps(att_part_d, indent=2))


if __name__ == "__main__":
    main()
