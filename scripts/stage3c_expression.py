#!/usr/bin/env python3
"""
Stage 3c — Face Visibility Audit & Expression Signals Evaluation (Offline).

Implements Parts 1–5:
  1. Face Visibility Audit with OpenCV YuNet (full-res up to 3000 px) vs existing pipeline,
     plus desktop contact sheets in ~/Desktop/culling_contact_sheets/.
  2. Per-face features on full-resolution 30%-margin crops upscaled >= 256 px:
     - MediaPipe FaceLandmarker blendshapes & head yaw/pitch.
     - Zero-shot SigLIP logits on face crops (10 prompts).
     - Zero-shot SigLIP logits on whole photos (13 prompts).
     - Per-photo aggregation (max, min, mean, largest) with NaN for missing faces.
  3. Feature-by-feature evaluation (SAM and ATTIRE separately):
     - Whole-burst bootstrap AUC (1000 resamples) and 95% CI.
     - Within-burst pair accuracy with whole-burst bootstrap 95% CI.
     - Candidate identification (AUC >= 0.58 or <= 0.42 in both datasets, same direction).
     - Permutation test (200 burst-level keep shuffles) for expected false candidates.
  4. Small Logistic Regression model (L2, C=0.1, standardized, balanced) if >= 3 candidates exist.
  5. Group-photo blink safety check (blink > 0.6 across all faces, multi-face keep counts).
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CROP_PROMPTS: List[Tuple[str, str]] = [
    ("smiling", "a photo of a person smiling"),
    ("laughing", "a photo of a person laughing"),
    ("neutral", "a photo of a person with a neutral expression"),
    ("looking_camera", "a photo of a person looking at the camera"),
    ("looking_away", "a photo of a person looking away"),
    ("eyes_closed", "a photo of a person with eyes closed"),
    ("candid_person", "a candid photo of a person"),
    ("posed_person", "a posed photo of a person"),
    ("joyful_moment", "a joyful moment"),
    ("cute_moment", "a cute moment"),
]

WHOLE_EXTRA_PROMPTS: List[Tuple[str, str]] = [
    ("candid_moment", "a candid moment"),
    ("posed_group", "a posed group portrait"),
    ("friends_laughing", "a photo of a group of friends laughing"),
]

WHOLE_PROMPTS: List[Tuple[str, str]] = CROP_PROMPTS + WHOLE_EXTRA_PROMPTS

MP_FEATURE_NAMES: List[str] = [
    "mp_smile",
    "mp_blink",
    "mp_eye_squint",
    "mp_jaw_open",
    "mp_brow_raise",
    "mp_brow_down",
    "mp_mouth_frown",
    "mp_gaze_offset",
    "mp_head_yaw",
    "mp_head_pitch",
]

EYE_LOOK_KEYS: List[str] = [
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
]


def load_dataset_dataframe(output_dir: Path) -> pd.DataFrame:
    """
    Loads eval_components.csv (preserving chronological order and burst groups)
    and populates exact pipeline face_count from .internal/metadata/*.json if present.
    """
    eval_csv = output_dir / "eval_components.csv"
    if not eval_csv.exists():
        raise FileNotFoundError(f"Expected {eval_csv}")
    df = pd.read_csv(eval_csv)

    meta_dir = output_dir / ".internal" / "metadata"
    if meta_dir.exists():
        fcs: List[int] = []
        for fn in df["filename"]:
            mp_json = meta_dir / f"{fn}.json"
            if mp_json.exists():
                data = json.loads(mp_json.read_text())
                fcs.append(len(data.get("faces", [])))
            else:
                fcs.append(int(df.loc[df["filename"] == fn, "face_count"].iloc[0]) if "face_count" in df.columns else 0)
        df["pipeline_face_count"] = fcs
    else:
        df["pipeline_face_count"] = df["face_count"].fillna(0).astype(int) if "face_count" in df.columns else 0

    df["is_keep"] = df["in_my_keeps"].apply(lambda x: 1 if str(x).lower() in {"yes", "1", "true"} else 0)
    return df


def detect_faces_yunet_on_image(
    img_bgr: np.ndarray,
    detector: Any,
    max_side: int = 3000,
) -> List[Dict[str, Any]]:
    """
    Detects faces in BGR image with longest side capped at max_side,
    returning boxes [x, y, bw, bh] mapped back to full-resolution coordinates
    sorted descending by bounding box area.
    """
    h, w = img_bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        det_w, det_h = int(round(w * scale)), int(round(h * scale))
        det_img = cv2.resize(img_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_w, det_h = w, h
        det_img = img_bgr

    detector.setInputSize((det_w, det_h))
    _, raw_faces = detector.detect(det_img)
    if raw_faces is None or len(raw_faces) == 0:
        return []

    results: List[Dict[str, Any]] = []
    for row in raw_faces:
        bx, by, bw, bh = [float(v) / scale for v in row[:4]]
        score = float(row[-1])
        # Clamp box inside original image bounds
        x1 = max(0.0, bx)
        y1 = max(0.0, by)
        x2 = min(float(w), bx + bw)
        y2 = min(float(h), by + bh)
        cw = max(1.0, x2 - x1)
        ch = max(1.0, y2 - y1)
        results.append(
            {
                "box": [x1, y1, cw, ch],
                "score": score,
                "area": cw * ch,
                "height_pct": (ch / float(h)) * 100.0,
            }
        )

    results.sort(key=lambda d: d["area"], reverse=True)
    return results


def crop_and_upscale_face(
    img_bgr: np.ndarray,
    box: List[float],
    margin_ratio: float = 0.30,
    min_short_side: int = 256,
) -> np.ndarray:
    """
    Crops face box [x, y, w, h] with margin_ratio on each side from full-resolution img_bgr,
    clamps to image bounds, and upscales if shorter side < min_short_side.
    """
    h, w = img_bgr.shape[:2]
    bx, by, bw, bh = box
    mx = bw * margin_ratio
    my = bh * margin_ratio
    x1 = max(0, int(round(bx - mx)))
    y1 = max(0, int(round(by - my)))
    x2 = min(w, int(round(bx + bw + mx)))
    y2 = min(h, int(round(by + bh + my)))

    crop = img_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros((min_short_side, min_short_side, 3), dtype=np.uint8)

    short_side = min(ch, cw)
    if short_side < min_short_side:
        up_scale = float(min_short_side) / float(short_side)
        new_w = max(min_short_side, int(round(cw * up_scale)))
        new_h = max(min_short_side, int(round(ch * up_scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return crop


def extract_yaw_pitch_deg(transform_matrix: np.ndarray) -> Tuple[float, float]:
    """Extracts head yaw and pitch (in degrees) from a 4x4 MediaPipe facial transformation matrix."""
    R = transform_matrix[:3, :3]
    zx, zy, zz = float(R[0, 2]), float(R[1, 2]), float(R[2, 2])
    yaw = math.degrees(math.atan2(zx, zz))
    pitch = math.degrees(math.atan2(-zy, math.sqrt(zx * zx + zz * zz)))
    return yaw, pitch


def extract_mediapipe_face_features(crop_bgr: np.ndarray, landmarker: Any) -> Dict[str, Any]:
    """
    Runs MediaPipe FaceLandmarker on a BGR face crop.
    If landmarks are found, selects the face closest to crop center (0.5, 0.5)
    and computes requested blendshape features + yaw/pitch.
    Otherwise marks no_landmarks=True with NaN features.
    """
    import mediapipe as mp

    empty: Dict[str, Any] = {"no_landmarks": True}
    for k in MP_FEATURE_NAMES:
        empty[k] = np.nan

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = landmarker.detect(mp_img)

    if not res.face_blendshapes or len(res.face_blendshapes) == 0:
        return empty

    # Choose landmark face closest to crop center (in case neighbors enter margin)
    best_idx = 0
    if res.face_landmarks and len(res.face_landmarks) > 1:
        best_dist = float("inf")
        for idx, lms in enumerate(res.face_landmarks):
            cx = float(np.mean([pt.x for pt in lms]))
            cy = float(np.mean([pt.y for pt in lms]))
            dist = (cx - 0.5) ** 2 + (cy - 0.5) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

    scores = {c.category_name: float(c.score) for c in res.face_blendshapes[best_idx]}

    yaw, pitch = np.nan, np.nan
    if res.facial_transformation_matrixes and len(res.facial_transformation_matrixes) > best_idx:
        yaw, pitch = extract_yaw_pitch_deg(res.facial_transformation_matrixes[best_idx])

    return {
        "no_landmarks": False,
        "mp_smile": 0.5 * (scores.get("mouthSmileLeft", 0.0) + scores.get("mouthSmileRight", 0.0)),
        "mp_blink": max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)),
        "mp_eye_squint": 0.5 * (scores.get("eyeSquintLeft", 0.0) + scores.get("eyeSquintRight", 0.0)),
        "mp_jaw_open": scores.get("jawOpen", 0.0),
        "mp_brow_raise": scores.get("browInnerUp", 0.0),
        "mp_brow_down": 0.5 * (scores.get("browDownLeft", 0.0) + scores.get("browDownRight", 0.0)),
        "mp_mouth_frown": 0.5 * (scores.get("mouthFrownLeft", 0.0) + scores.get("mouthFrownRight", 0.0)),
        "mp_gaze_offset": max(scores.get(k, 0.0) for k in EYE_LOOK_KEYS),
        "mp_head_yaw": yaw,
        "mp_head_pitch": pitch,
    }


def extract_or_load_dataset_features(
    dataset_name: str,
    df: pd.DataFrame,
    image_dir: Path,
    yunet_path: Path,
    landmarker_path: Path,
    cache_dir: Path,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], pd.DataFrame]:
    """
    Runs Parts 1 & 2 on a dataset (or loads cached results from disk):
      - Returns (photo_features_df, per_photo_face_records, per_face_df)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    faces_json_cache = cache_dir / f"{dataset_name.lower()}_faces_raw.json"
    photo_feat_cache = cache_dir / f"{dataset_name.lower()}_photo_features.csv"
    face_feat_cache = cache_dir / f"{dataset_name.lower()}_face_features.csv"

    if faces_json_cache.exists() and photo_feat_cache.exists() and face_feat_cache.exists():
        photo_df = pd.read_csv(photo_feat_cache, dtype={"duplicate_group_id": str})
        photo_df["duplicate_group_id"] = photo_df["duplicate_group_id"].fillna("")
        face_df = pd.read_csv(face_feat_cache)
        raw_faces = json.loads(faces_json_cache.read_text())
        if list(photo_df["filename"]) == list(df["filename"]):
            return photo_df, raw_faces, face_df

    import mediapipe as mp
    import torch
    from transformers import AutoModel, AutoProcessor

    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), score_threshold=0.5)
    lm_options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(lm_options)

    device = "cpu"
    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    siglip_model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(device)
    siglip_model.eval()

    # Precompute normalized text embeddings for all 13 prompts once
    prompt_texts = [p[1] for p in WHOLE_PROMPTS]
    with torch.no_grad():
        text_inputs = processor(text=prompt_texts, padding="max_length", return_tensors="pt").to(device)
        text_out = siglip_model.get_text_features(**text_inputs)
        text_feat = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out
        text_embeds = text_feat / text_feat.norm(dim=-1, keepdim=True)
        logit_scale = siglip_model.logit_scale.exp()
        logit_bias = siglip_model.logit_bias

    def score_pil_batch(pil_imgs: List[Image.Image], n_prompts: int) -> np.ndarray:
        if not pil_imgs:
            return np.zeros((0, n_prompts), dtype=np.float32)
        all_logits: List[np.ndarray] = []
        bs = 32
        for i in range(0, len(pil_imgs), bs):
            batch = pil_imgs[i : i + bs]
            img_in = processor(images=batch, return_tensors="pt").to(device)
            with torch.no_grad():
                img_out = siglip_model.get_image_features(**img_in)
                img_feat = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out
                img_embeds = img_feat / img_feat.norm(dim=-1, keepdim=True)
                logits = torch.matmul(img_embeds, text_embeds[:n_prompts].T) * logit_scale + logit_bias
                all_logits.append(logits.cpu().numpy())
        return np.vstack(all_logits).astype(np.float32)

    raw_photo_faces: List[Dict[str, Any]] = []
    face_rows: List[Dict[str, Any]] = []
    crop_pils: List[Image.Image] = []
    whole_pils: List[Image.Image] = []

    print(f"[{dataset_name}] Processing {len(df)} full-res photos (YuNet + MediaPipe)...")
    for p_idx, row in df.iterrows():
        fn = row["filename"]
        img_path = image_dir / fn
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read {img_path}")
        h, w = img_bgr.shape[:2]

        # Whole photo PIL (resized cleanly for SigLIP storage in memory)
        whole_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        whole_pil.thumbnail((672, 672), Image.Resampling.BILINEAR)
        whole_pils.append(whole_pil)

        faces = detect_faces_yunet_on_image(img_bgr, detector, max_side=3000)
        raw_photo_faces.append({"filename": fn, "img_w": w, "img_h": h, "faces": faces})

        for f_idx, f_info in enumerate(faces):
            crop_bgr = crop_and_upscale_face(img_bgr, f_info["box"], margin_ratio=0.30, min_short_side=256)
            mp_feats = extract_mediapipe_face_features(crop_bgr, landmarker)

            crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            crop_pils.append(crop_pil)

            face_rec: Dict[str, Any] = {
                "filename": fn,
                "photo_idx": p_idx,
                "face_idx": f_idx,  # 0 is largest face
                "is_keep": int(row["is_keep"]),
                "yunet_score": f_info["score"],
                "face_height_pct": f_info["height_pct"],
            }
            face_rec.update(mp_feats)
            face_rows.append(face_rec)

    print(f"[{dataset_name}] Scoring {len(crop_pils)} face crops & {len(whole_pils)} whole photos with SigLIP...")
    crop_logits = score_pil_batch(crop_pils, len(CROP_PROMPTS))
    whole_logits = score_pil_batch(whole_pils, len(WHOLE_PROMPTS))

    crop_col_names = [f"crop_siglip_{slug}" for slug, _ in CROP_PROMPTS]
    for i, rec in enumerate(face_rows):
        for j, cname in enumerate(crop_col_names):
            rec[cname] = float(crop_logits[i, j])

    face_df = pd.DataFrame(face_rows)

    # Per-photo aggregation
    per_face_feat_cols = MP_FEATURE_NAMES + crop_col_names
    photo_records: List[Dict[str, Any]] = []

    faces_by_photo: Dict[int, pd.DataFrame] = (
        {idx: g for idx, g in face_df.groupby("photo_idx")} if not face_df.empty else {}
    )

    for p_idx, row in df.iterrows():
        rec: Dict[str, Any] = {
            "filename": row["filename"],
            "is_keep": int(row["is_keep"]),
            "duplicate_group_id": row["duplicate_group_id"],
            "pipeline_face_count": int(row["pipeline_face_count"]),
        }
        p_faces = faces_by_photo.get(p_idx)
        n_faces = 0 if p_faces is None else len(p_faces)
        rec["num_faces"] = n_faces
        rec["largest_face_height_pct"] = float(p_faces.iloc[0]["face_height_pct"]) if n_faces > 0 else np.nan

        for col in per_face_feat_cols:
            if n_faces == 0:
                rec[f"{col}_max"] = np.nan
                rec[f"{col}_min"] = np.nan
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_largest"] = np.nan
            else:
                vals = p_faces[col].dropna().values
                if len(vals) == 0:
                    rec[f"{col}_max"] = np.nan
                    rec[f"{col}_min"] = np.nan
                    rec[f"{col}_mean"] = np.nan
                else:
                    rec[f"{col}_max"] = float(np.max(vals))
                    rec[f"{col}_min"] = float(np.min(vals))
                    rec[f"{col}_mean"] = float(np.mean(vals))
                # Largest face is face_idx == 0 (first row)
                l_val = p_faces.iloc[0][col]
                rec[f"{col}_largest"] = float(l_val) if pd.notna(l_val) else np.nan

        for j, (slug, _) in enumerate(WHOLE_PROMPTS):
            rec[f"whole_siglip_{slug}"] = float(whole_logits[p_idx, j])

        photo_records.append(rec)

    photo_df = pd.DataFrame(photo_records)

    # Save caches
    faces_json_cache.write_text(json.dumps(raw_photo_faces))
    photo_df.to_csv(photo_feat_cache, index=False)
    face_df.to_csv(face_feat_cache, index=False)

    return photo_df, raw_photo_faces, face_df


def build_contact_sheet(
    title: str,
    items: List[Dict[str, Any]],
    image_dir: Path,
    out_path: Path,
    draw_boxes: bool = False,
    cols: int = 6,
    thumb_size: Tuple[int, int] = (240, 200),
) -> Path:
    """Builds a labeled contact sheet from full-res photos (optionally drawing YuNet boxes)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    pad = 10
    header_h = 44
    label_h = 26

    n_items = len(items)
    if n_items == 0:
        img = Image.new("RGB", (900, 120), color=(28, 30, 34))
        draw = ImageDraw.Draw(img)
        draw.text((20, 20), title, fill=(255, 255, 255), font=font)
        draw.text((20, 60), "0 photos matched this criterion.", fill=(200, 200, 200), font=font)
        img.save(out_path, "JPEG", quality=90)
        return out_path

    rows = math.ceil(n_items / cols)
    cell_w = thumb_size[0] + pad * 2
    cell_h = thumb_size[1] + label_h + pad * 2
    sheet_w = cols * cell_w + pad * 2
    sheet_h = header_h + rows * cell_h + pad * 2

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, sheet_w, header_h], fill=(16, 18, 22))
    draw.text((pad + 6, 15), title, fill=(255, 255, 255), font=font)

    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * cell_w
        y0 = header_h + pad + r * cell_h

        fn = item["filename"]
        bgr = cv2.imread(str(image_dir / fn))
        if bgr is not None:
            if draw_boxes:
                thickness = max(4, int(round(max(bgr.shape[:2]) / 350.0)))
                for f in item.get("faces", []):
                    bx, by, bw, bh = [int(round(v)) for v in f["box"]]
                    cv2.rectangle(bgr, (bx, by), (bx + bw, by + bh), (0, 255, 100), thickness)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            pil_img.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        else:
            pil_img = Image.new("RGB", thumb_size, color=(60, 60, 60))

        thumb = Image.new("RGB", thumb_size, color=(12, 12, 14))
        off_x = (thumb_size[0] - pil_img.width) // 2
        off_y = (thumb_size[1] - pil_img.height) // 2
        thumb.paste(pil_img, (off_x, off_y))

        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], fill=(35, 37, 42), outline=(55, 58, 65))
        sheet.paste(thumb, (x0 + pad, y0 + pad))
        label = fn if len(fn) <= 28 else f"...{fn[-25:]}"
        draw.text((x0 + pad, y0 + pad + thumb_size[1] + 6), label, fill=(235, 235, 235), font=font)

    sheet.save(out_path, "JPEG", quality=88)
    return out_path


def compute_within_burst_pair_accuracy(
    df: pd.DataFrame,
    y_true: np.ndarray,
    values: np.ndarray,
    group_col: str = "duplicate_group_id",
) -> Tuple[float, int, List[Tuple[int, int]]]:
    """
    Computes within-burst pair accuracy across bursts that contain >= 1 valid keep
    and >= 1 valid non-keep (both non-NaN). Ties count as 0.5.
    Returns (accuracy, total_pairs, per_mixed_burst_wins_and_totals).
    Notice per_mixed_burst_wins_and_totals stores (wins_x2: int, n_pairs: int) for fast bootstrap.
    """
    df_reset = df.reset_index(drop=True)
    valid_mask = ~np.isnan(values)
    per_burst_stats: List[Tuple[float, int]] = []
    total_wins = 0.0
    total_pairs = 0

    for _, g_df in df_reset.groupby(group_col, sort=False):
        idx = g_df.index.values
        idx = idx[valid_mask[idx]]
        if len(idx) < 2:
            continue
        k_idx = idx[y_true[idx] == 1]
        nk_idx = idx[y_true[idx] == 0]
        if len(k_idx) == 0 or len(nk_idx) == 0:
            continue

        k_vals = values[k_idx][:, None]  # (K, 1)
        nk_vals = values[nk_idx][None, :]  # (1, NK)
        wins = float(np.sum(k_vals > nk_vals) + 0.5 * np.sum(k_vals == nk_vals))
        pairs = int(len(k_idx) * len(nk_idx))

        per_burst_stats.append((wins, pairs))
        total_wins += wins
        total_pairs += pairs

    acc = (total_wins / total_pairs) if total_pairs > 0 else float("nan")
    return acc, total_pairs, per_burst_stats


def evaluate_single_feature(
    df: pd.DataFrame,
    y_true: np.ndarray,
    values: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
    group_col: str = "duplicate_group_id",
) -> Dict[str, Any]:
    """
    Evaluates a single per-photo feature:
      - coverage (n_photos, n_keeps)
      - AUC and 95% burst-resample bootstrap CI
      - within-burst pair accuracy, n_pairs, and 95% burst-resample bootstrap CI
    """
    valid_mask = ~np.isnan(values)
    sub_y = y_true[valid_mask]
    sub_val = values[valid_mask]
    sub_groups = df[group_col].values[valid_mask]

    n_covered = int(np.sum(valid_mask))
    n_keeps_covered = int(np.sum(sub_y == 1))

    if n_covered == 0 or len(np.unique(sub_y)) < 2:
        auc_pt, auc_lo, auc_hi = float("nan"), float("nan"), float("nan")
    else:
        auc_pt = float(roc_auc_score(sub_y, sub_val))
        unique_groups = np.unique(sub_groups)
        n_g = len(unique_groups)
        g_to_idx = {g: np.where(sub_groups == g)[0] for g in unique_groups}

        rng = np.random.RandomState(seed)
        boot_aucs: List[float] = []
        for _ in range(n_bootstraps):
            s_groups = rng.choice(unique_groups, size=n_g, replace=True)
            s_idx = np.concatenate([g_to_idx[g] for g in s_groups])
            sy = sub_y[s_idx]
            if len(np.unique(sy)) < 2:
                continue
            boot_aucs.append(float(roc_auc_score(sy, sub_val[s_idx])))

        if boot_aucs:
            auc_lo = float(np.percentile(boot_aucs, 2.5))
            auc_hi = float(np.percentile(boot_aucs, 97.5))
        else:
            auc_lo, auc_hi = auc_pt, auc_pt

    pair_acc, n_pairs, per_burst_stats = compute_within_burst_pair_accuracy(df, y_true, values, group_col)
    if n_pairs > 0 and per_burst_stats:
        b_wins = np.array([s[0] for s in per_burst_stats], dtype=float)
        b_pairs = np.array([s[1] for s in per_burst_stats], dtype=float)
        n_mb = len(per_burst_stats)
        rng_p = np.random.RandomState(seed)
        boot_pairs: List[float] = []
        for _ in range(n_bootstraps):
            pick = rng_p.randint(0, n_mb, size=n_mb)
            tot_p = np.sum(b_pairs[pick])
            if tot_p > 0:
                boot_pairs.append(float(np.sum(b_wins[pick]) / tot_p))
        pair_lo = float(np.percentile(boot_pairs, 2.5)) if boot_pairs else pair_acc
        pair_hi = float(np.percentile(boot_pairs, 97.5)) if boot_pairs else pair_acc
    else:
        pair_lo, pair_hi = float("nan"), float("nan")

    return {
        "n_covered": n_covered,
        "n_keeps_covered": n_keeps_covered,
        "auc": auc_pt,
        "auc_ci_lo": auc_lo,
        "auc_ci_hi": auc_hi,
        "pair_acc": pair_acc,
        "n_pairs": n_pairs,
        "pair_ci_lo": pair_lo,
        "pair_ci_hi": pair_hi,
    }


def is_candidate_pair(auc_a: float, auc_b: float, high_thresh: float = 0.58, low_thresh: float = 0.42) -> bool:
    """
    A feature is a candidate iff AUC >= high_thresh in BOTH datasets
    OR AUC <= low_thresh in BOTH datasets (same direction).
    """
    if np.isnan(auc_a) or np.isnan(auc_b):
        return False
    return (auc_a >= high_thresh and auc_b >= high_thresh) or (auc_a <= low_thresh and auc_b <= low_thresh)


def shuffle_keep_labels_across_bursts(
    df: pd.DataFrame,
    y_true: np.ndarray,
    rng: np.random.RandomState,
    group_col: str = "duplicate_group_id",
) -> np.ndarray:
    """
    Shuffles keep labels across bursts while respecting burst structure:
      - Permutes keep-label vectors among bursts of the same size
      - Also shuffles label order within each multi-photo burst
    Preserves exact total keep count and burst-size keep distribution.
    """
    df_reset = df.reset_index(drop=True)
    y_perm = np.zeros_like(y_true)
    buckets: Dict[int, List[np.ndarray]] = {}
    patterns: Dict[int, List[np.ndarray]] = {}

    for _, g_df in df_reset.groupby(group_col, sort=False):
        idx = g_df.index.values
        sz = len(idx)
        buckets.setdefault(sz, []).append(idx)
        pat = y_true[idx].copy()
        rng.shuffle(pat)
        patterns.setdefault(sz, []).append(pat)

    for sz, idx_list in buckets.items():
        pat_list = patterns[sz]
        perm_order = rng.permutation(len(pat_list))
        for b_i, target_idx in enumerate(idx_list):
            y_perm[target_idx] = pat_list[perm_order[b_i]]

    return y_perm


def run_candidate_permutation_test(
    sam_df: pd.DataFrame,
    att_df: pd.DataFrame,
    feature_cols: List[str],
    n_perms: int = 200,
    seed: int = 42,
) -> Tuple[float, List[int]]:
    """
    Runs n_perms shuffles of keep labels across bursts in both datasets and counts
    how many features qualify as candidates in each permutation.
    """
    rng = np.random.RandomState(seed)
    sam_y = sam_df["is_keep"].values
    att_y = att_df["is_keep"].values

    sam_vals = {c: sam_df[c].values.astype(float) for c in feature_cols}
    att_vals = {c: att_df[c].values.astype(float) for c in feature_cols}
    sam_masks = {c: ~np.isnan(v) for c, v in sam_vals.items()}
    att_masks = {c: ~np.isnan(v) for c, v in att_vals.items()}

    counts: List[int] = []
    for _ in range(n_perms):
        ys = shuffle_keep_labels_across_bursts(sam_df, sam_y, rng)
        ya = shuffle_keep_labels_across_bursts(att_df, att_y, rng)

        cand_count = 0
        for c in feature_cols:
            ms, ma = sam_masks[c], att_masks[c]
            ys_c, ya_c = ys[ms], ya[ma]
            if len(np.unique(ys_c)) < 2 or len(np.unique(ya_c)) < 2:
                continue
            auc_s = float(roc_auc_score(ys_c, sam_vals[c][ms]))
            auc_a = float(roc_auc_score(ya_c, att_vals[c][ma]))
            if is_candidate_pair(auc_s, auc_a):
                cand_count += 1
        counts.append(cand_count)

    return float(np.mean(counts)), counts


def run_part4_small_model(
    sam_df: pd.DataFrame,
    att_df: pd.DataFrame,
    candidates: List[str],
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Runs Part 4 (only if len(candidates) >= 3):
      LogisticRegression(penalty='l2', C=0.1, class_weight='balanced') on standardized candidates.
      Cross-dataset evaluation: SAM -> ATTIRE and ATTIRE -> SAM.
    """
    def eval_direction(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
        X_tr = train_df[candidates].values.astype(float)
        y_tr = train_df["is_keep"].values
        X_te = test_df[candidates].values.astype(float)
        y_te = test_df["is_keep"].values

        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed),
        )
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]

        res = evaluate_single_feature(test_df, y_te, probs, n_bootstraps=n_bootstraps, seed=seed)

        # Recall at top 30% and top 20%
        n_total = len(test_df)
        n_keeps = int(np.sum(y_te))
        order = np.argsort(-probs, kind="mergesort")
        ranks = np.empty(n_total, dtype=int)
        ranks[order] = np.arange(n_total)

        top30_k = int(round(0.30 * n_total))
        top20_k = int(round(0.20 * n_total))
        r30 = float(np.sum((ranks < top30_k) & (y_te == 1)) / n_keeps) if n_keeps > 0 else 0.0
        r20 = float(np.sum((ranks < top20_k) & (y_te == 1)) / n_keeps) if n_keeps > 0 else 0.0

        res["recall_top30"] = r30
        res["recall_top20"] = r20
        return res

    return {
        "SAM->ATTIRE": eval_direction(sam_df, att_df),
        "ATTIRE->SAM": eval_direction(att_df, sam_df),
    }


def compute_visibility_audit(photo_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Computes Part 1b face visibility statistics for keeps vs non-keeps."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, mask in [("keeps", photo_df["is_keep"] == 1), ("non_keeps", photo_df["is_keep"] == 0)]:
        sub = photo_df[mask]
        n = len(sub)
        pipe_with = int((sub["pipeline_face_count"] > 0).sum())
        yunet_with = int((sub["num_faces"] > 0).sum())
        med_faces = float(sub["num_faces"].median()) if n > 0 else 0.0
        mean_faces = float(sub["num_faces"].mean()) if n > 0 else 0.0
        heights = sub["largest_face_height_pct"].dropna()
        med_height = float(heights.median()) if len(heights) > 0 else float("nan")
        out[label] = {
            "n": n,
            "pipeline_with_face": pipe_with,
            "pipeline_pct": (pipe_with / n * 100.0) if n > 0 else 0.0,
            "yunet_with_face": yunet_with,
            "yunet_pct": (yunet_with / n * 100.0) if n > 0 else 0.0,
            "median_faces": med_faces,
            "mean_faces": mean_faces,
            "median_largest_height_pct": med_height,
        }
    return out


def compute_blink_safety_check(photo_df: pd.DataFrame, face_df: pd.DataFrame, blink_thresh: float = 0.6) -> Dict[str, int]:
    """
    Computes Part 5 group-photo blink safety counts:
      - photos with >=1 face having mp_blink > blink_thresh
      - how many of those are keeps
      - how many keeps have >=2 faces
    """
    if face_df.empty:
        return {
            "photos_any_blink_gt_thresh": 0,
            "keeps_any_blink_gt_thresh": 0,
            "keeps_multi_face": int(((photo_df["is_keep"] == 1) & (photo_df["num_faces"] >= 2)).sum()),
        }

    blink_faces = face_df[face_df["mp_blink"] > blink_thresh]
    blink_photo_idxs = set(blink_faces["photo_idx"].unique())
    keep_idxs = set(photo_df.index[photo_df["is_keep"] == 1].values)

    return {
        "photos_any_blink_gt_thresh": len(blink_photo_idxs),
        "keeps_any_blink_gt_thresh": len(blink_photo_idxs.intersection(keep_idxs)),
        "keeps_multi_face": int(((photo_df["is_keep"] == 1) & (photo_df["num_faces"] >= 2)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 3c — Face Visibility Audit & Expression Signals")
    parser.add_argument("--sam-dir", type=str, default="test_datasets/SAM")
    parser.add_argument("--sam-output", type=str, default="/tmp/output_sam")
    parser.add_argument("--attire-dir", type=str, default="test_datasets/Attire Show")
    parser.add_argument("--attire-output", type=str, default="/tmp/output_attire_show")
    parser.add_argument("--yunet-model", type=str, default="models/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--landmarker-model", type=str, default="face_landmarker.task")
    parser.add_argument("--cache-dir", type=str, default="/tmp/stage3c_cache")
    parser.add_argument(
        "--contact-sheets-dir",
        type=str,
        default=str(Path.home() / "Desktop" / "culling_contact_sheets"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    yunet_path = Path(args.yunet_model)
    landmarker_path = Path(args.landmarker_model)
    if not landmarker_path.exists():
        landmarker_path = Path("models/face_landmarker.task")
    cache_dir = Path(args.cache_dir)
    cs_dir = Path(args.contact_sheets_dir)
    cs_dir.mkdir(parents=True, exist_ok=True)

    sam_base = load_dataset_dataframe(Path(args.sam_output))
    att_base = load_dataset_dataframe(Path(args.attire_output))

    sam_photo_df, sam_raw_faces, sam_face_df = extract_or_load_dataset_features(
        "SAM", sam_base, Path(args.sam_dir), yunet_path, landmarker_path, cache_dir, seed=args.seed
    )
    att_photo_df, att_raw_faces, att_face_df = extract_or_load_dataset_features(
        "ATTIRE", att_base, Path(args.attire_dir), yunet_path, landmarker_path, cache_dir, seed=args.seed
    )

    # Landmark failure stats
    sam_no_lm = int(sam_face_df["no_landmarks"].sum()) if not sam_face_df.empty else 0
    att_no_lm = int(att_face_df["no_landmarks"].sum()) if not att_face_df.empty else 0

    # Part 1: Visibility Audit & Contact Sheets
    sam_vis = compute_visibility_audit(sam_photo_df)
    att_vis = compute_visibility_audit(att_photo_df)

    rng = np.random.RandomState(args.seed)
    cs_paths: Dict[str, Path] = {}
    for dname, p_df, raw_faces, img_dir in [
        ("sam", sam_photo_df, sam_raw_faces, Path(args.sam_dir)),
        ("attire", att_photo_df, att_raw_faces, Path(args.attire_dir)),
    ]:
        keep_zero_idx = p_df.index[(p_df["is_keep"] == 1) & (p_df["num_faces"] == 0)].values
        keep_pos_idx = p_df.index[(p_df["is_keep"] == 1) & (p_df["num_faces"] > 0)].values

        samp_zero = rng.choice(keep_zero_idx, size=min(24, len(keep_zero_idx)), replace=False) if len(keep_zero_idx) > 0 else []
        samp_pos = rng.choice(keep_pos_idx, size=min(24, len(keep_pos_idx)), replace=False) if len(keep_pos_idx) > 0 else []

        zero_items = [raw_faces[int(i)] for i in samp_zero]
        pos_items = [raw_faces[int(i)] for i in samp_pos]

        p_zero = cs_dir / f"{dname}_keeps_no_faces.jpg"
        p_pos = cs_dir / f"{dname}_keeps_with_faces.jpg"
        build_contact_sheet(
            f"{dname.upper()}: Keeps with ZERO faces found by YuNet (showing {len(zero_items)} of {len(keep_zero_idx)})",
            zero_items,
            img_dir,
            p_zero,
            draw_boxes=False,
        )
        build_contact_sheet(
            f"{dname.upper()}: Keeps WITH faces found by YuNet (showing {len(pos_items)} of {len(keep_pos_idx)})",
            pos_items,
            img_dir,
            p_pos,
            draw_boxes=True,
        )
        cs_paths[f"{dname}_zero"] = p_zero
        cs_paths[f"{dname}_with"] = p_pos

    # Part 3: Feature Evaluation
    exclude_cols = {"filename", "is_keep", "duplicate_group_id", "pipeline_face_count"}
    feature_cols = [c for c in sam_photo_df.columns if c not in exclude_cols]

    sam_y = sam_photo_df["is_keep"].values
    att_y = att_photo_df["is_keep"].values

    eval_rows: List[Dict[str, Any]] = []
    for col in feature_cols:
        s_res = evaluate_single_feature(sam_photo_df, sam_y, sam_photo_df[col].values.astype(float), n_bootstraps=1000, seed=args.seed)
        a_res = evaluate_single_feature(att_photo_df, att_y, att_photo_df[col].values.astype(float), n_bootstraps=1000, seed=args.seed)
        max_dev = max(
            abs(s_res["auc"] - 0.5) if not np.isnan(s_res["auc"]) else 0.0,
            abs(a_res["auc"] - 0.5) if not np.isnan(a_res["auc"]) else 0.0,
        )
        cand = is_candidate_pair(s_res["auc"], a_res["auc"])
        eval_rows.append(
            {
                "feature": col,
                "max_dev": max_dev,
                "is_candidate": cand,
                "sam": s_res,
                "attire": a_res,
            }
        )

    eval_rows.sort(key=lambda r: r["max_dev"], reverse=True)
    candidates = [r["feature"] for r in eval_rows if r["is_candidate"]]

    # Permutation test
    perm_mean, perm_counts = run_candidate_permutation_test(sam_photo_df, att_photo_df, feature_cols, n_perms=200, seed=args.seed)

    # Part 4: Small model if >= 3 candidates
    part4_res = None
    if len(candidates) >= 3:
        part4_res = run_part4_small_model(sam_photo_df, att_photo_df, candidates, n_bootstraps=1000, seed=args.seed)

    # Part 5: Group-photo blink safety check
    sam_blink = compute_blink_safety_check(sam_photo_df, sam_face_df, blink_thresh=0.6)
    att_blink = compute_blink_safety_check(att_photo_df, att_face_df, blink_thresh=0.6)

    # Save structured summary JSON to cache_dir for inspection
    summary = {
        "n_features_tested": len(feature_cols),
        "sam_faces_total": int(len(sam_face_df)),
        "sam_faces_no_landmarks": sam_no_lm,
        "attire_faces_total": int(len(att_face_df)),
        "attire_faces_no_landmarks": att_no_lm,
        "part1_visibility": {"SAM": sam_vis, "ATTIRE": att_vis},
        "contact_sheets": {k: str(v) for k, v in cs_paths.items()},
        "candidates": candidates,
        "perm_expected_candidates": perm_mean,
        "perm_max_candidates": int(max(perm_counts)),
        "part4": part4_res,
        "part5_blink": {"SAM": sam_blink, "ATTIRE": att_blink},
        "part3_eval": eval_rows,
    }
    summary_path = cache_dir / "stage3c_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x))

    # Also save formatted Part 3 markdown tables
    md_lines: List[str] = []
    for dkey, title in [("sam", "SAM Feature Evaluation (N=237, 42 Keeps)"), ("attire", "ATTIRE Feature Evaluation (N=108, 38 Keeps)")]:
        md_lines.append(f"### {title}\n")
        md_lines.append("| Feature | Covers (Photos / Keeps) | AUC [95% CI] | Within-Burst Pair Acc [95% CI] (Pairs) | Candidate |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for r in eval_rows:
            m = r[dkey]
            cov = f"{m['n_covered']} / {m['n_keeps_covered']}"
            auc_s = f"{m['auc']:.3f} [{m['auc_ci_lo']:.3f}, {m['auc_ci_hi']:.3f}]" if not np.isnan(m["auc"]) else "N/A"
            pair_s = f"{m['pair_acc']:.3f} [{m['pair_ci_lo']:.3f}, {m['pair_ci_hi']:.3f}] ({m['n_pairs']})" if m["n_pairs"] > 0 else "N/A (0)"
            c_mark = "YES" if r["is_candidate"] else "no"
            md_lines.append(f"| `{r['feature']}` | {cov} | {auc_s} | {pair_s} | {c_mark} |")
        md_lines.append("")

    md_path = cache_dir / "stage3c_tables.md"
    md_path.write_text("\n".join(md_lines))

    print("\n=== STAGE 3C SUMMARY ===")
    print(f"SAM faces: {len(sam_face_df)} (no landmarks: {sam_no_lm})")
    print(f"ATTIRE faces: {len(att_face_df)} (no landmarks: {att_no_lm})")
    print("Visibility SAM:", json.dumps(sam_vis, indent=2))
    print("Visibility ATTIRE:", json.dumps(att_vis, indent=2))
    print(f"Total features tested: {len(feature_cols)}")
    print(f"Candidates ({len(candidates)}): {candidates}")
    print(f"Permutation expected candidates (200 runs): mean={perm_mean:.2f}, max={max(perm_counts)}")
    print("Part 5 Blink Check SAM:", sam_blink)
    print("Part 5 Blink Check ATTIRE:", att_blink)
    print(f"Saved summary JSON: {summary_path}")
    print(f"Saved markdown tables: {md_path}")


if __name__ == "__main__":
    main()
