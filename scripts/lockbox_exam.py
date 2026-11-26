#!/usr/bin/env python3
"""
Lockbox Exam Script — runs frozen v2 pipeline + safe-reject rules + personalized ranking checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from culler.ranking.personalize import FEATURE_NAMES, fit_model  # noqa: E402
from scripts.eval_ranking import (  # noqa: E402
    _auc_and_recall30,
    make_fav_from_anywhere_split,
)

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".dng",
}


def validate_repo_and_workdir(
    work_dir: Path,
    repo_root: Path = REPO_ROOT,
    allow_dirty: bool = False,
) -> str:
    """
    Ensures work_dir is outside repo_root and (unless allow_dirty=True) there are
    no uncommitted changes under src/ or scripts/. Returns current HEAD commit hash.
    """
    repo_res = repo_root.resolve()
    work_res = work_dir.expanduser().resolve()
    if work_res == repo_res or repo_res in work_res.parents:
        raise ValueError(
            f"--work-dir ({work_res}) must be outside the git repository ({repo_res})."
        )

    status_out = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src/", "scripts/"],
        cwd=str(repo_res),
        text=True,
    ).strip()
    if status_out and not allow_dirty:
        raise RuntimeError(
            "Refusing to run lockbox exam with uncommitted changes under src/ or scripts/:\n"
            + status_out
        )

    commit_hash = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_res), text=True
    ).strip()
    return f"{commit_hash}+dirty" if status_out else commit_hash


def match_keeps(
    photos_dir: Path,
    keeps_dir: Path,
    ignore_case: bool = False,
) -> Dict[str, Any]:
    """
    Validates keeps against photos in photos_dir.
    When ignore_case=False, requires exact filename match.
    When ignore_case=True, allows unique case-insensitive matches across stem and extension.
    Non-image files in keeps_dir (such as .xmp sidecars) are ignored and summarized.
    Aborts if any image keep is unmatched, ambiguous, or fewer than 12 keeps exist.
    """
    if not photos_dir.exists() or not photos_dir.is_dir():
        raise FileNotFoundError(f"--photos directory not found: {photos_dir}")
    if not keeps_dir.exists() or not keeps_dir.is_dir():
        raise FileNotFoundError(f"--keeps directory not found: {keeps_dir}")

    photo_names = sorted(
        p.name
        for p in photos_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    keep_names: List[str] = []
    ignored_extensions: Counter[str] = Counter()
    for p in sorted(keeps_dir.iterdir(), key=lambda item: item.name):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext in SUPPORTED_EXTENSIONS:
            keep_names.append(p.name)
        else:
            ignored_extensions[ext if ext else "(no extension)"] += 1

    photo_set = set(photo_names)
    lower_to_actual: Dict[str, List[str]] = {}
    for name in photo_names:
        lower_to_actual.setdefault(name.lower(), []).append(name)

    matched_names: set[str] = set()
    case_changed_count = 0
    case_diffs: List[Tuple[str, str]] = []
    ambiguous: List[Tuple[str, List[str]]] = []
    unmatched: List[str] = []

    for k in keep_names:
        if k in photo_set:
            matched_names.add(k)
            continue
        ci_matches = lower_to_actual.get(k.lower(), [])
        if ignore_case:
            if len(ci_matches) == 1:
                matched_names.add(ci_matches[0])
                case_changed_count += 1
            elif len(ci_matches) > 1:
                ambiguous.append((k, ci_matches))
            else:
                unmatched.append(k)
        else:
            if ci_matches:
                case_diffs.append((k, ci_matches[0]))
            unmatched.append(k)

    if ambiguous:
        amb_msg = "; ".join(f"'{k}' -> {m}" for k, m in ambiguous)
        raise ValueError(f"Keep matching aborted: ambiguous matches: {amb_msg}")
    if case_diffs:
        diff_msg = "; ".join(f"'{k}' vs '{actual}'" for k, actual in case_diffs)
        raise ValueError(
            f"Keep matching aborted: case-only filename difference(s): {diff_msg}"
        )
    if unmatched:
        raise ValueError(
            f"Keep matching aborted: {len(unmatched)} unmatched keep(s): {unmatched}"
        )
    if len(keep_names) < 12:
        raise ValueError(
            f"Keep matching aborted: at least 12 keeps required (found {len(keep_names)})."
        )

    n_photos = len(photo_names)
    n_keeps = len(matched_names)
    return {
        "photo_count": n_photos,
        "keep_count": n_keeps,
        "keep_rate": float(n_keeps / n_photos) if n_photos > 0 else 0.0,
        "keep_names": matched_names,
        "case_changed_count": case_changed_count,
        "ignored_extensions": dict(sorted(ignored_extensions.items())),
    }


def compute_local_sharpness_ratios(
    cls_df: pd.DataFrame, column: str, window: int = 41
) -> np.ndarray:
    """
    Computes value / local_median(value) over the capture-ordered neighbourhood
    (20 before, 20 after, self included). Missing/invalid ratios default to 0.0.
    """
    if column not in cls_df.columns:
        return np.zeros(len(cls_df), dtype=float)

    vals = pd.to_numeric(cls_df[column], errors="coerce").to_numpy(dtype=float)
    n = len(vals)
    half = max(1, window) // 2
    ratios = np.zeros(n, dtype=float)
    for idx in range(n):
        v = vals[idx]
        if math.isnan(v) or math.isinf(v):
            continue
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        win = [float(w) for w in vals[lo:hi] if not math.isnan(w) and not math.isinf(w)]
        if win:
            med = float(np.median(win))
            if med > 0.0:
                ratios[idx] = float(v / med)
    return ratios


def compute_sharpness_baseline_q(cls_df: pd.DataFrame) -> np.ndarray:
    """
    Computes untrained baseline Q = crop_sharpness / local_median(crop_sharpness)
    over the 41-photo capture-ordered neighbourhood (20 before, 20 after, self included).
    Missing/invalid ratios default to 0.0.
    """
    return compute_local_sharpness_ratios(cls_df, "crop_sharpness", window=41)


def _render_reject_sheet_page(
    subset: pd.DataFrame,
    total_rejects: int,
    page_idx: int,
    total_pages: int,
    keep_names: set[str],
    previews_dir: Path,
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subset = subset.reset_index(drop=True)
    n = len(subset)
    font = ImageFont.load_default()

    if n == 0:
        img = Image.new("RGB", (760, 120), (24, 25, 28))
        draw = ImageDraw.Draw(img)
        draw.text(
            (16, 20),
            "REJECTS Contact Sheet (0 rejected photos)",
            fill=(255, 255, 255),
            font=font,
        )
        img.save(out_path, "JPEG", quality=90)
        return out_path

    cols = min(6, n)
    rows = math.ceil(n / cols)
    tw, th = 260, 185
    pad, header_h, footer_h = 10, 40, 56
    cw, ch = tw + 2 * pad, th + footer_h + 2 * pad
    sheet = Image.new(
        "RGB", (cols * cw + 2 * pad, header_h + rows * ch + 2 * pad), (24, 25, 28)
    )
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, sheet.width, header_h], fill=(16, 18, 22))
    draw.text(
        (14, 12),
        f"REJECT Contact Sheet {page_idx}/{total_pages} ({n} tiles; {total_rejects} total rejects; green=keep)",
        fill=(255, 255, 255),
        font=font,
    )

    for idx, row in subset.iterrows():
        r, c = idx // cols, idx % cols
        x0, y0 = pad + c * cw, header_h + pad + r * ch
        fn = str(row["filename"])
        is_keep = fn in keep_names
        reason = str(row.get("classification_reasons", "") or "").strip()
        crop_r = float(row.get("crop_ratio", 0.0) or 0.0)
        tile_r = float(row.get("tile_ratio", 0.0) or 0.0)

        border = (50, 205, 50) if is_keep else (70, 74, 84)
        draw.rectangle(
            [x0, y0, x0 + cw - 1, y0 + ch - 1],
            fill=(35, 37, 42),
            outline=border,
            width=4 if is_keep else 1,
        )

        stem = Path(fn).stem
        matches = sorted(previews_dir.glob(f"{stem}_*.jpg")) if previews_dir.exists() else []
        if matches:
            with Image.open(matches[-1]) as im:
                im = im.convert("RGB")
                im.thumbnail((tw, th), Image.Resampling.LANCZOS)
                ox = x0 + pad + (tw - im.width) // 2
                oy = y0 + pad + (th - im.height) // 2
                sheet.paste(im, (ox, oy))

        fn_short = fn if len(fn) <= 34 else f"...{fn[-31:]}"
        reason_short = reason if len(reason) <= 34 else f"{reason[:31]}..."
        draw.text((x0 + pad, y0 + pad + th + 4), fn_short, fill=(240, 240, 240), font=font)
        draw.text(
            (x0 + pad, y0 + pad + th + 19),
            reason_short,
            fill=(255, 160, 160) if is_keep else (200, 200, 200),
            font=font,
        )
        draw.text(
            (x0 + pad, y0 + pad + th + 35),
            f"crop_r={crop_r:.3f} | tile_r={tile_r:.3f}",
            fill=(170, 205, 255),
            font=font,
        )

    sheet.save(out_path, "JPEG", quality=90)
    return out_path


def build_rejects_contact_sheets(
    reject_rows: pd.DataFrame,
    keep_names: set[str],
    previews_dir: Path,
    work_dir: Path,
    per_sheet: int = 30,
) -> List[Path]:
    """Saves rejects_sheet_1.jpg, rejects_sheet_2.jpg, ... covering every rejected photo."""
    if len(reject_rows) == 0:
        return [
            _render_reject_sheet_page(
                reject_rows,
                total_rejects=0,
                page_idx=1,
                total_pages=1,
                keep_names=keep_names,
                previews_dir=previews_dir,
                out_path=work_dir / "rejects_sheet_1.jpg",
            )
        ]

    ordered = reject_rows.copy()
    sort_cols = [c for c in ["crop_ratio", "filename"] if c in ordered.columns]
    if sort_cols:
        ordered = ordered.sort_values(by=sort_cols, ascending=True)
    ordered = ordered.reset_index(drop=True)

    total = len(ordered)
    total_pages = math.ceil(total / per_sheet)
    paths: List[Path] = []
    for page_idx in range(1, total_pages + 1):
        chunk = ordered.iloc[(page_idx - 1) * per_sheet : page_idx * per_sheet]
        out_p = work_dir / f"rejects_sheet_{page_idx}.jpg"
        paths.append(
            _render_reject_sheet_page(
                chunk,
                total_rejects=total,
                page_idx=page_idx,
                total_pages=total_pages,
                keep_names=keep_names,
                previews_dir=previews_dir,
                out_path=out_p,
            )
        )
    return paths


def evaluate_ranking_section(
    feat_df: pd.DataFrame,
    k_values: List[int],
    seeds: List[int],
) -> List[Dict[str, Any]]:
    X_all = feat_df[FEATURE_NAMES].copy()
    if "has_face" in X_all.columns:
        X_all["has_face"] = X_all["has_face"].astype(float)
    q_scores_all = compute_sharpness_baseline_q(feat_df)
    cls_all = (
        feat_df["classification"].astype(str).to_numpy()
        if "classification" in feat_df.columns
        else np.array(["REVIEW"] * len(feat_df))
    )

    results: List[Dict[str, Any]] = []
    for k in k_values:
        aucs: List[float] = []
        r30s: List[float] = []
        q_aucs: List[float] = []
        rev_aucs: List[float] = []
        rev_r30s: List[float] = []
        rev_q_aucs: List[float] = []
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

            X_picks = X_all.iloc[picks]
            y_picks = np.ones(len(picks), dtype=int)
            X_np = X_all.iloc[np_idx].reset_index(drop=True)
            oof_scores = np.zeros(n_np, dtype=float)

            for f_i in range(5):
                te_pos = list(range(bounds[f_i], bounds[f_i + 1]))
                tr_pos = [p for p in range(n_np) if p < bounds[f_i] or p >= bounds[f_i + 1]]
                X_tr = pd.concat([X_picks, X_np.iloc[tr_pos]], ignore_index=True)
                y_tr = np.concatenate([y_picks, np.zeros(len(tr_pos), dtype=int)])
                model = fit_model(X_tr, y_tr)
                oof_scores[te_pos] = model.score(X_np.iloc[te_pos])

            auc, r30 = _auc_and_recall30(y_np, oof_scores)
            q_auc = float(roc_auc_score(y_np, q_scores_all[np_idx]))
            aucs.append(auc)
            r30s.append(r30)
            q_aucs.append(q_auc)

            rev_mask = cls_all[np_idx] == "REVIEW"
            y_rev = y_np[rev_mask]
            if len(np.unique(y_rev)) >= 2:
                r_auc, r_r30 = _auc_and_recall30(y_rev, oof_scores[rev_mask])
                rq_auc = float(roc_auc_score(y_rev, q_scores_all[np_idx][rev_mask]))
                rev_aucs.append(r_auc)
                rev_r30s.append(r_r30)
                rev_q_aucs.append(rq_auc)

        results.append(
            {
                "k": k,
                "valid_seeds": valid_seeds,
                "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                "auc_std": float(np.std(aucs)) if aucs else float("nan"),
                "share_auc_gt_05": float(np.mean([a > 0.5 for a in aucs])) if aucs else 0.0,
                "r30_mean": float(np.mean(r30s)) if r30s else float("nan"),
                "r30_std": float(np.std(r30s)) if r30s else float("nan"),
                "q_auc_mean": float(np.mean(q_aucs)) if q_aucs else float("nan"),
                "review_auc_mean": float(np.mean(rev_aucs)) if rev_aucs else float("nan"),
                "review_auc_std": float(np.std(rev_aucs)) if rev_aucs else float("nan"),
                "review_share_auc_gt_05": float(np.mean([a > 0.5 for a in rev_aucs]))
                if rev_aucs
                else 0.0,
                "review_r30_mean": float(np.mean(rev_r30s)) if rev_r30s else float("nan"),
                "review_r30_std": float(np.std(rev_r30s)) if rev_r30s else float("nan"),
                "review_q_auc_mean": float(np.mean(rev_q_aucs)) if rev_q_aucs else float("nan"),
            }
        )
    return results


def evaluate_criteria(
    keep_count: int,
    keeps_in_reject: int,
    ranking_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    r1_limit = max(1, math.floor(0.05 * keep_count))
    r1_pass = keeps_in_reject <= r1_limit

    largest_row = max(ranking_rows, key=lambda r: r["k"])
    k_used = largest_row["k"]
    auc_mean = largest_row["auc_mean"]
    share_gt_05 = largest_row["share_auc_gt_05"]
    diff_vs_q = auc_mean - largest_row["q_auc_mean"]

    k1_pass = bool(not math.isnan(auc_mean) and auc_mean >= 0.58)
    k2_pass = bool(share_gt_05 >= 0.90)
    k3_pass = bool(not math.isnan(diff_vs_q) and diff_vs_q >= 0.03)

    overall = (
        "RANKING: SUPPORTED"
        if (k1_pass and k2_pass and k3_pass)
        else "RANKING: NOT SUPPORTED (ship as experimental command-line tool only)"
    )

    return {
        "r1_pass": r1_pass,
        "r1_measured": keeps_in_reject,
        "r1_limit": r1_limit,
        "largest_k": k_used,
        "k1_pass": k1_pass,
        "k1_measured": auc_mean,
        "k1_threshold": 0.58,
        "k2_pass": k2_pass,
        "k2_measured": share_gt_05,
        "k2_threshold": 0.90,
        "k3_pass": k3_pass,
        "k3_measured": diff_vs_q,
        "k3_threshold": 0.03,
        "overall": overall,
    }


def format_criteria_lines(criteria: Dict[str, Any]) -> List[str]:
    """Formats R1-R2, K1-K3, and overall ranking lines for console output."""
    return [
        (
            f"R1: {'PASS' if criteria['r1_pass'] else 'FAIL'} "
            f"(keeps in REJECT = {criteria['r1_measured']}, allowed <= {criteria['r1_limit']})"
        ),
        (
            "R2: (manual) Photographer must confirm that at least 80% of the rejected photos "
            "in rejects_sheet_1.jpg (and any subsequent sheets) are ones they would discard"
        ),
        (
            f"K1 (K={criteria['largest_k']}): {'PASS' if criteria['k1_pass'] else 'FAIL'} "
            f"(mean AUC = {criteria['k1_measured']:.4f} >= {criteria['k1_threshold']:.4f})"
        ),
        (
            f"K2 (K={criteria['largest_k']}): {'PASS' if criteria['k2_pass'] else 'FAIL'} "
            f"(share AUC > 0.5 = {criteria['k2_measured']:.0%} >= 90%)"
        ),
        (
            f"K3 (K={criteria['largest_k']}): {'PASS' if criteria['k3_pass'] else 'FAIL'} "
            f"(mean AUC - Q mean AUC = {criteria['k3_measured']:+.4f} >= {criteria['k3_threshold']:.4f})"
        ),
        str(criteria["overall"]),
    ]


def _parse_k_values(raw: str, keep_count: int) -> List[int]:
    if keep_count < 24:
        return [8]
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return sorted(set(vals)) if vals else [8, 16]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Lockbox Exam for frozen v2 engine.")
    parser.add_argument("--photos", required=True, help="Directory with original shoot photos")
    parser.add_argument("--keeps", required=True, help="Directory with photographer keep photos")
    parser.add_argument("--work-dir", required=True, help="Output work directory outside repo")
    parser.add_argument("--k-values", default="8,16", help="Comma-separated K values (default: 8,16)")
    parser.add_argument("--seeds", type=int, default=20, help="Number of random seeds 0..seeds-1")
    parser.add_argument(
        "--keeps-ignore-case",
        action="store_true",
        help="Allow keeps to match photos ignoring filename case (one-to-one required).",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Allow running during development with uncommitted changes under src/ or scripts/.",
    )
    args = parser.parse_args(argv)

    photos_dir = Path(args.photos)
    keeps_dir = Path(args.keeps)
    work_dir = Path(args.work_dir).expanduser().resolve()

    commit_hash = validate_repo_and_workdir(
        work_dir, repo_root=REPO_ROOT, allow_dirty=args.dev
    )
    print(f"Commit hash: {commit_hash}")

    keep_info = match_keeps(photos_dir, keeps_dir, ignore_case=args.keeps_ignore_case)
    ignored_exts = keep_info["ignored_extensions"]
    ignored_total = sum(ignored_exts.values())
    ignored_str = ", ".join(f"{ext} x{cnt}" for ext, cnt in ignored_exts.items()) or "none"
    print(
        f"Keeps matched: {keep_info['keep_count']} "
        f"(case-changed: {keep_info['case_changed_count']}) | "
        f"Ignored non-image files: {ignored_total} ({ignored_str})"
    )
    keep_names = keep_info["keep_names"]
    effective_ks = _parse_k_values(args.k_values, keep_info["keep_count"])

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "output"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "main.py"),
            "-i",
            str(photos_dir),
            "-o",
            str(out_dir),
            "--profile",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )

    raw_cls = pd.read_csv(out_dir / "classification.csv", dtype={"duplicate_group_id": str})
    raw_cls["duplicate_group_id"] = raw_cls["duplicate_group_id"].fillna("")
    raw_cls["is_keep"] = raw_cls["filename"].astype(str).isin(keep_names).astype(int)
    raw_cls["crop_ratio"] = compute_local_sharpness_ratios(
        raw_cls, "crop_sharpness", window=41
    )
    raw_cls["tile_ratio"] = compute_local_sharpness_ratios(
        raw_cls, "tile_p90_sharpness", window=41
    )

    burst_count = int(
        len({b for b in raw_cls["duplicate_group_id"].astype(str) if b != ""})
    )
    print(
        f"Dataset: {keep_info['photo_count']} photos | {keep_info['keep_count']} keeps "
        f"({keep_info['keep_rate']:.1%}) | {burst_count} bursts | K values: {effective_ks}"
    )

    # RULES section
    rej_df = raw_cls[raw_cls["classification"] == "REJECT"]
    rev_df = raw_cls[raw_cls["classification"] == "REVIEW"]
    keeps_in_reject = int(rej_df["is_keep"].sum())

    reason_counts: Counter[str] = Counter()
    for val in rej_df.get("classification_reasons", pd.Series(dtype=str)).fillna(""):
        for part in str(val).split("|"):
            p = part.strip()
            if p:
                reason_counts[p] += 1

    sheet_paths = build_rejects_contact_sheets(
        rej_df,
        keep_names=keep_names,
        previews_dir=out_dir / ".internal" / "previews",
        work_dir=work_dir,
        per_sheet=30,
    )

    print("\n=== RULES ===")
    print(
        f"REJECT: {len(rej_df)} (keeps in REJECT: {keeps_in_reject}) | "
        f"REVIEW: {len(rev_df)} (keeps in REVIEW: {int(rev_df['is_keep'].sum())})"
    )
    print("Reject reasons count:", dict(sorted(reason_counts.items())))
    print(
        "Rejects contact sheets:",
        ", ".join(str(p) for p in sheet_paths),
    )

    # RANKING section
    seeds = list(range(args.seeds))
    ranking_rows = evaluate_ranking_section(raw_cls, effective_ks, seeds)

    print("\n=== RANKING (5-fold burst-safe CV) ===")
    for r in ranking_rows:
        print(
            f"K={r['k']} (seeds={r['valid_seeds']}): "
            f"[All] AUC={r['auc_mean']:.4f} ± {r['auc_std']:.4f}, Share>0.5={r['share_auc_gt_05']:.0%}, "
            f"R@30%={r['r30_mean']:.4f} ± {r['r30_std']:.4f}, Q_AUC={r['q_auc_mean']:.4f} | "
            f"[REVIEW-only] AUC={r['review_auc_mean']:.4f} ± {r['review_auc_std']:.4f}, "
            f"Share>0.5={r['review_share_auc_gt_05']:.0%}, "
            f"R@30%={r['review_r30_mean']:.4f} ± {r['review_r30_std']:.4f}, Q_AUC={r['review_q_auc_mean']:.4f}"
        )

    # CRITERIA section
    criteria = evaluate_criteria(keep_info["keep_count"], keeps_in_reject, ranking_rows)
    print("\n=== CRITERIA ===")
    for line in format_criteria_lines(criteria):
        print(line)

    payload = {
        "commit_hash": commit_hash,
        "photos_dir": str(photos_dir),
        "keeps_dir": str(keeps_dir),
        "keep_matching": {
            "ignore_case": bool(args.keeps_ignore_case),
            "case_changed_count": keep_info["case_changed_count"],
            "ignored_extensions": ignored_exts,
        },
        "photo_count": keep_info["photo_count"],
        "keep_count": keep_info["keep_count"],
        "keep_rate": keep_info["keep_rate"],
        "burst_count": burst_count,
        "k_values": effective_ks,
        "seeds": args.seeds,
        "rules": {
            "reject_total": int(len(rej_df)),
            "review_total": int(len(rev_df)),
            "keeps_in_reject": keeps_in_reject,
            "reason_counts": dict(sorted(reason_counts.items())),
            "rejects_sheets": [str(p) for p in sheet_paths],
        },
        "ranking": ranking_rows,
        "criteria": criteria,
    }

    (work_dir / "exam_report.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Lockbox Exam Report",
        "",
        f"- **Commit**: `{commit_hash}`",
        f"- **Dataset**: `{photos_dir.name}` ({keep_info['photo_count']} photos, {keep_info['keep_count']} keeps, {keep_info['keep_rate']:.1%}, {burst_count} bursts)",
        f"- **Keep matching**: `ignore_case={args.keeps_ignore_case}`, `case_changed={keep_info['case_changed_count']}`, `ignored={ignored_str}`",
        "",
        "## Rules",
        f"- `REJECT`: {len(rej_df)} (`{keeps_in_reject}` keeps) | `REVIEW`: {len(rev_df)} (`{int(rev_df['is_keep'].sum())}` keeps)",
        f"- Reject reasons: `{dict(sorted(reason_counts.items()))}`",
        f"- Contact sheets: {', '.join(f'`{p}`' for p in sheet_paths)}",
        "",
        "## Ranking",
        "| K | Seeds | All AUC Mean ± SD | All Share > 0.5 | All R@30% ± SD | Q AUC | REVIEW AUC Mean ± SD | REVIEW Share > 0.5 | REVIEW R@30% ± SD |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ranking_rows:
        md_lines.append(
            f"| {r['k']} | {r['valid_seeds']} | {r['auc_mean']:.4f} ± {r['auc_std']:.4f} | "
            f"{r['share_auc_gt_05']:.0%} | {r['r30_mean']:.4f} ± {r['r30_std']:.4f} | {r['q_auc_mean']:.4f} | "
            f"{r['review_auc_mean']:.4f} ± {r['review_auc_std']:.4f} | {r['review_share_auc_gt_05']:.0%} | "
            f"{r['review_r30_mean']:.4f} ± {r['review_r30_std']:.4f} |"
        )
    md_lines.extend(["", "## Criteria"])
    md_lines.extend(f"- {line}" for line in format_criteria_lines(criteria))
    md_lines.append("")
    (work_dir / "exam_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
