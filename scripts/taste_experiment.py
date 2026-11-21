"""
Stage 3b — Taste Model Experiment.

Evaluates an image-embedding taste model (SigLIP base patch16-224) vs M5 and random guessing:
  - T1: Logistic regression on SigLIP embeddings (predict_proba of keep)
  - T2: Rank blend: 0.7 * rank_pct(T1) + 0.3 * rank_pct(M5)
  - Baselines: M5 alone, and Random Guessing

Protocols:
  (i)   Cross-dataset: Train SAM, Test ATTIRE
  (ii)  Cross-dataset: Train ATTIRE, Test SAM
  (iii) Within-dataset: 5-fold CV (contiguous blocks at burst boundaries) on SAM and ATTIRE

Outputs:
  - Complete metrics table: top 30%, top 20%, avg percentile rank, top 15% precision,
    burst pick agreement, and AUC with 95% cluster-bootstrap CI.
  - Contact sheet for protocol (i): Top 15 ATTIRE photos + 15 lowest-ranked ATTIRE keeps.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.candidates import run_model_m5


def to_rank_pct(scores: np.ndarray) -> np.ndarray:
    """
    Normalizes scores to percentile ranks in [0, 1] where 1.0 is highest (best)
    and 0.0 is lowest (worst).
    """
    n = len(scores)
    if n <= 1:
        return np.ones(n, dtype=float)
    ranks = rankdata(scores, method="average")
    return (ranks - 1.0) / (n - 1.0)


def get_5_fold_boundaries(df: pd.DataFrame, group_col: str = "duplicate_group_id") -> List[int]:
    """
    Computes 5 fold cut boundaries [c0, c1, c2, c3, c4, c5] such that:
      - c0 = 0, c5 = len(df)
      - Folds are contiguous sequences along capture / dataframe order
      - No burst (identified by group_col) is split across any fold boundary
      - Fold sizes are as close to N/5 as possible
    """
    n = len(df)
    group_spans: Dict[str, List[int]] = {}
    for idx, gid in enumerate(df[group_col]):
        if gid not in group_spans:
            group_spans[gid] = [idx, idx]
        else:
            group_spans[gid][1] = idx

    valid_cuts: List[int] = []
    for c in range(1, n):
        crosses = any(mn < c and mx >= c for mn, mx in group_spans.values())
        if not crosses:
            valid_cuts.append(c)

    cuts: List[int] = []
    last_c = 0
    for k in range(1, 5):
        target = int(round(k * n / 5.0))
        # Valid candidates strictly greater than last_c with enough remaining valid cuts
        candidates = [
            c for c in valid_cuts
            if c > last_c and (4 - k) <= (len(valid_cuts) - valid_cuts.index(c) - 1)
        ]
        if not candidates:
            raise ValueError(f"Cannot find valid cut for fold {k}")
        best_c = min(candidates, key=lambda c: abs(c - target))
        cuts.append(best_c)
        last_c = best_c

    return [0] + cuts + [n]


def compute_bootstrap_auc(
    df: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
    group_col: str = "duplicate_group_id",
) -> Tuple[float, float, float]:
    """
    Calculates the ROC AUC point estimate and 95% bootstrap confidence interval
    by resampling whole bursts (clusters of duplicate_group_id) with replacement.
    """
    auc_point = float(roc_auc_score(y_true, scores))

    groups = df[group_col].values
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    group_to_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    rng = np.random.RandomState(seed)
    boot_aucs: List[float] = []

    for _ in range(n_bootstraps):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        sampled_idx = np.concatenate([group_to_indices[g] for g in sampled_groups])

        y_sample = y_true[sampled_idx]
        if len(np.unique(y_sample)) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y_sample, scores[sampled_idx])))

    if not boot_aucs:
        return auc_point, auc_point, auc_point

    ci_lower = float(np.percentile(boot_aucs, 2.5))
    ci_upper = float(np.percentile(boot_aucs, 97.5))
    return auc_point, ci_lower, ci_upper


def evaluate_taste_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    model_name: str,
    n_bootstraps: int = 1000,
    seed: int = 42,
    group_col: str = "duplicate_group_id",
) -> Dict[str, Any]:
    """
    Computes all required metrics for a given model scoring vector on a dataset:
      - keeps in top 30% and top 20% (counts and %)
      - average percentile rank of keeps (0 = top, 100 = bottom, 50 = random)
      - precision of top 15% (shortlist) vs overall keep rate
      - burst pick agreement vs expected random agreement
      - AUC with 95% whole-burst bootstrap interval
    """
    n_total = len(df)
    n_keeps = int(np.sum(y_true))
    overall_keep_rate = (n_keeps / n_total * 100.0) if n_total > 0 else 0.0

    # Ranks descending by score: rank 0 = best/highest score
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n_total, dtype=float)
    ranks[order] = np.arange(n_total, dtype=float)

    # Percentile ranks: 0.0 = top of ranking, 100.0 = bottom of ranking
    pct_ranks = (ranks / (n_total - 1) * 100.0) if n_total > 1 else np.zeros(n_total)
    avg_pct_rank = float(np.mean(pct_ranks[y_true == 1])) if n_keeps > 0 else 50.0

    # Top 30% cutoff
    top30_k = int(round(0.30 * n_total))
    top30_mask = ranks < top30_k
    k_in_top30 = int(np.sum(top30_mask & (y_true == 1)))
    recall_top30 = (k_in_top30 / n_keeps * 100.0) if n_keeps > 0 else 0.0

    # Top 20% cutoff
    top20_k = int(round(0.20 * n_total))
    top20_mask = ranks < top20_k
    k_in_top20 = int(np.sum(top20_mask & (y_true == 1)))
    recall_top20 = (k_in_top20 / n_keeps * 100.0) if n_keeps > 0 else 0.0

    # Top 15% cutoff (the "shortlist")
    top15_k = max(1, int(round(0.15 * n_total)))
    top15_mask = ranks < top15_k
    k_in_top15 = int(np.sum(top15_mask & (y_true == 1)))
    precision_top15 = (k_in_top15 / top15_k * 100.0)

    # Burst pick agreement
    burst_matches = 0
    expected_random_sum = 0.0
    burst_count_with_keeps = 0

    if group_col in df.columns:
        groups = df.groupby(group_col)
        for gid, b_df in groups:
            if not gid or len(b_df) <= 1:
                continue
            b_indices = b_df.index.values
            b_y = y_true[b_indices]
            b_k_count = int(np.sum(b_y))
            if b_k_count == 0:
                continue

            burst_count_with_keeps += 1
            expected_random_sum += b_k_count / len(b_df)

            # Model pick: argmax score in burst
            b_scores = scores[b_indices]
            best_idx = int(np.argmax(b_scores))
            if b_y[best_idx] == 1:
                burst_matches += 1

    burst_agreement_pct = (burst_matches / burst_count_with_keeps * 100.0) if burst_count_with_keeps > 0 else 0.0
    burst_random_pct = (expected_random_sum / burst_count_with_keeps * 100.0) if burst_count_with_keeps > 0 else 0.0

    # AUC and bootstrap CI
    auc_pt, ci_lo, ci_hi = compute_bootstrap_auc(
        df, y_true, scores, n_bootstraps=n_bootstraps, seed=seed, group_col=group_col
    )

    return {
        "model": model_name,
        "n_total": n_total,
        "n_keeps": n_keeps,
        "overall_keep_rate": overall_keep_rate,
        "k_in_top30": k_in_top30,
        "recall_top30": recall_top30,
        "k_in_top20": k_in_top20,
        "recall_top20": recall_top20,
        "avg_pct_rank": avg_pct_rank,
        "k_in_top15": k_in_top15,
        "top15_k": top15_k,
        "precision_top15": precision_top15,
        "burst_matches": burst_matches,
        "burst_count_with_keeps": burst_count_with_keeps,
        "burst_agreement_pct": burst_agreement_pct,
        "burst_random_pct": burst_random_pct,
        "auc": auc_pt,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
    }


def compute_random_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
    group_col: str = "duplicate_group_id",
) -> Dict[str, Any]:
    """
    Computes expected analytical and simulated metrics for Random Guessing.
    """
    n_total = len(df)
    n_keeps = int(np.sum(y_true))
    overall_keep_rate = (n_keeps / n_total * 100.0) if n_total > 0 else 0.0

    top15_k = max(1, int(round(0.15 * n_total)))

    # Burst random pick
    burst_count_with_keeps = 0
    expected_random_sum = 0.0
    if group_col in df.columns:
        groups = df.groupby(group_col)
        for gid, b_df in groups:
            if not gid or len(b_df) <= 1:
                continue
            b_y = y_true[b_df.index.values]
            b_k = int(np.sum(b_y))
            if b_k > 0:
                burst_count_with_keeps += 1
                expected_random_sum += b_k / len(b_df)

    burst_random_pct = (expected_random_sum / burst_count_with_keeps * 100.0) if burst_count_with_keeps > 0 else 0.0

    # Empirical random simulation for AUC CI
    rng = np.random.RandomState(seed)
    random_scores = rng.uniform(0.0, 1.0, size=n_total)
    auc_pt, ci_lo, ci_hi = compute_bootstrap_auc(
        df, y_true, random_scores, n_bootstraps=n_bootstraps, seed=seed, group_col=group_col
    )

    return {
        "model": "Random",
        "n_total": n_total,
        "n_keeps": n_keeps,
        "overall_keep_rate": overall_keep_rate,
        "k_in_top30": int(round(0.30 * n_keeps)),
        "recall_top30": 30.0,
        "k_in_top20": int(round(0.20 * n_keeps)),
        "recall_top20": 20.0,
        "avg_pct_rank": 50.0,
        "k_in_top15": int(round(top15_k * (n_keeps / n_total))),
        "top15_k": top15_k,
        "precision_top15": overall_keep_rate,
        "burst_matches": int(round(expected_random_sum)),
        "burst_count_with_keeps": burst_count_with_keeps,
        "burst_agreement_pct": burst_random_pct,
        "burst_random_pct": burst_random_pct,
        "auc": 0.5000,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
    }


def extract_or_load_siglip_embeddings(
    df: pd.DataFrame,
    output_dir: Path,
    cache_path: Path,
    batch_size: int = 32,
    device: str = "cpu",
) -> np.ndarray:
    """
    Extracts L2-normalized 768-dim embeddings using google/siglip-base-patch16-224
    from cached preview images, or loads them from disk cache if present and valid.
    """
    filenames = df["filename"].tolist()

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        cached_fns = list(data["filenames"])
        if cached_fns == filenames:
            return data["embeddings"].astype(np.float32)

    import torch
    from transformers import AutoModel, AutoProcessor

    preview_dir = output_dir / ".internal" / "previews"
    if not preview_dir.exists():
        raise FileNotFoundError(f"Preview directory not found: {preview_dir}")

    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(device)
    model.eval()

    feats: List[np.ndarray] = []
    for i in range(0, len(filenames), batch_size):
        batch_fns = filenames[i : i + batch_size]
        batch_imgs: List[Image.Image] = []
        for fn in batch_fns:
            stem = Path(fn).stem
            matches = list(preview_dir.glob(f"{stem}_*.jpg"))
            if not matches:
                matches = list(output_dir.rglob(f"{Path(fn).name}"))
            if not matches:
                raise FileNotFoundError(f"Could not find preview for {fn} in {preview_dir}")
            batch_imgs.append(Image.open(matches[0]).convert("RGB"))

        inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.get_image_features(**inputs)
            feat = out.pooler_output if hasattr(out, "pooler_output") else (
                out if isinstance(out, torch.Tensor) else out[0]
            )
            feat = feat / feat.norm(dim=-1, keepdim=True)
            feats.append(feat.cpu().numpy())

    all_feats = np.vstack(feats).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, embeddings=all_feats, filenames=np.array(filenames, dtype=object))
    return all_feats


def generate_protocol_i_contact_sheet(
    attire_df: pd.DataFrame,
    attire_output_dir: Path,
    t1_scores: np.ndarray,
    out_path: Path,
    thumb_size: Tuple[int, int] = (240, 240),
) -> Path:
    """
    Generates the contact sheet for Protocol (i):
      - Top 15 ATTIRE photos ranked by T1 (labelled with rank, green border if actual keep).
      - 15 lowest-ranked ATTIRE keeps (labelled with overall rank).
    """
    preview_dir = attire_output_dir / ".internal" / "previews"
    y_true = attire_df["in_my_keeps"].apply(lambda x: 1 if str(x).lower() in {"yes", "1", "true"} else 0).values

    order_desc = np.argsort(-t1_scores, kind="mergesort")
    ranks = np.empty(len(t1_scores), dtype=int)
    ranks[order_desc] = np.arange(1, len(t1_scores) + 1)

    top15_indices = list(order_desc[:15])

    # 15 lowest-ranked keeps (bottom of ranking by probability)
    keep_indices = [i for i in range(len(y_true)) if y_true[i] == 1]
    bottom15_keep_indices = sorted(keep_indices, key=lambda i: t1_scores[i])[:15]

    cols = 5
    border_w = 6
    pad = 12
    card_w = thumb_size[0] + pad * 2
    card_h = thumb_size[1] + 65 + pad * 2
    section_header_h = 50

    sheet_w = cols * card_w + pad * 2
    sheet_h = pad + (section_header_h + 3 * card_h) * 2 + 40

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    def draw_card(img_idx: int, rank_num: int, x: int, y: int, is_lowest_keep_sec: bool = False):
        fn = attire_df["filename"].iloc[img_idx]
        stem = Path(fn).stem
        matches = list(preview_dir.glob(f"{stem}_*.jpg"))
        if matches:
            raw_img = Image.open(matches[0]).convert("RGB")
        else:
            raw_img = Image.new("RGB", thumb_size, color=(60, 60, 60))

        raw_img.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        # Center in square thumb
        thumb = Image.new("RGB", thumb_size, color=(15, 15, 15))
        offset = ((thumb_size[0] - raw_img.width) // 2, (thumb_size[1] - raw_img.height) // 2)
        thumb.paste(raw_img, offset)

        is_keep = bool(y_true[img_idx] == 1)
        prob = float(t1_scores[img_idx])

        # Border color: Green for keep, Gray/Red for non-keep
        border_color = (40, 167, 69) if is_keep else (108, 117, 125)

        # Draw card background
        draw.rectangle([x, y, x + card_w - 1, y + card_h - 1], fill=(36, 38, 42), outline=(50, 52, 58))

        # Paste thumb
        img_x = x + pad
        img_y = y + pad
        sheet.paste(thumb, (img_x, img_y))

        # Draw border around thumbnail
        for b in range(border_w):
            draw.rectangle(
                [img_x - b, img_y - b, img_x + thumb_size[0] + b - 1, img_y + thumb_size[1] + b - 1],
                outline=border_color,
            )

        # Labels
        text_y = img_y + thumb_size[1] + 8
        tag = "KEEP" if is_keep else "NON-KEEP"
        tag_color = (100, 255, 120) if is_keep else (180, 180, 180)

        label_top = f"#{rank_num} of {len(y_true)}  (P={prob:.3f})"
        draw.text((img_x, text_y), label_top, fill=(255, 255, 255), font=font)
        draw.text((img_x, text_y + 16), f"Status: {tag}", fill=tag_color, font=font)

        disp_fn = fn if len(fn) <= 24 else f"...{fn[-21:]}"
        draw.text((img_x, text_y + 32), disp_fn, fill=(160, 165, 175), font=font)

    # Section 1: Top 15 ATTIRE photos
    draw.rectangle([0, 0, sheet_w, section_header_h], fill=(18, 20, 24))
    draw.text(
        (pad + 10, 16),
        "PROTOCOL (i): Top 15 ATTIRE Photos Ranked by T1 Taste Model (Green = Actual Keep)",
        fill=(255, 255, 255),
        font=font,
    )

    y_cursor = section_header_h + pad
    for i, idx in enumerate(top15_indices):
        r = i // cols
        c = i % cols
        card_x = pad + c * card_w
        card_y = y_cursor + r * card_h
        draw_card(idx, i + 1, card_x, card_y)

    # Section 2: 15 Lowest-Ranked Keeps
    y_cursor += 3 * card_h + pad
    draw.rectangle([0, y_cursor, sheet_w, y_cursor + section_header_h], fill=(18, 20, 24))
    draw.text(
        (pad + 10, y_cursor + 16),
        "PROTOCOL (i): 15 Lowest-Ranked ATTIRE Keeps (Taste Model's Biggest Misses)",
        fill=(255, 220, 100),
        font=font,
    )

    y_cursor += section_header_h + pad
    for i, idx in enumerate(bottom15_keep_indices):
        r = i // cols
        c = i % cols
        card_x = pad + c * card_w
        card_y = y_cursor + r * card_h
        draw_card(idx, ranks[idx], card_x, card_y, is_lowest_keep_sec=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=90)
    return out_path


def format_results_table(protocol_title: str, results: List[Dict[str, Any]]) -> str:
    """Formats a list of model metric dicts into a markdown table."""
    lines = [
        f"### {protocol_title}",
        "",
        "| Model | Top 30% Recall | Top 20% Recall | Avg % Rank | Top 15% Precision | Base Keep Rate | Burst Pick Agree | Random Burst Agree | AUC (95% Bootstrap CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        m = r["model"]
        r30 = f"{r['k_in_top30']}/{r['n_keeps']} ({r['recall_top30']:.1f}%)"
        r20 = f"{r['k_in_top20']}/{r['n_keeps']} ({r['recall_top20']:.1f}%)"
        apr = f"{r['avg_pct_rank']:.1f}"
        p15 = f"{r['k_in_top15']}/{r['top15_k']} ({r['precision_top15']:.1f}%)"
        bkr = f"{r['overall_keep_rate']:.1f}%"
        bpa = f"{r['burst_agreement_pct']:.1f}%"
        rpa = f"{r['burst_random_pct']:.1f}%"
        auc_str = f"{r['auc']:.3f} [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}]"

        lines.append(f"| **{m}** | {r30} | {r20} | {apr} | {p15} | {bkr} | {bpa} | {rpa} | {auc_str} |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Stage 3b — Taste Model Experiment")
    parser.add_argument("--sam-output", type=str, default="/tmp/output_sam", help="SAM output directory")
    parser.add_argument("--attire-output", type=str, default="/tmp/output_attire_show", help="ATTIRE output directory")
    parser.add_argument("--cache-dir", type=str, default="/tmp", help="Directory to cache SigLIP embeddings")
    parser.add_argument(
        "--contact-sheet",
        type=str,
        default="/tmp/contact_sheet_taste_attire.jpg",
        help="Path for Protocol (i) contact sheet",
    )
    parser.add_argument("--n-bootstraps", type=int, default=1000, help="Number of bootstrap iterations for AUC CI")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    sam_out = Path(args.sam_output)
    att_out = Path(args.attire_output)
    cache_dir = Path(args.cache_dir)

    print("Loading component data...")
    sam_df = pd.read_csv(sam_out / "eval_components.csv")
    att_df = pd.read_csv(att_out / "eval_components.csv")

    sam_y = sam_df["in_my_keeps"].apply(lambda x: 1 if str(x).lower() in {"yes", "1", "true"} else 0).values
    att_y = att_df["in_my_keeps"].apply(lambda x: 1 if str(x).lower() in {"yes", "1", "true"} else 0).values

    print(f"SAM: {len(sam_df)} photos, {sum(sam_y)} keeps ({sum(sam_y)/len(sam_df)*100:.1f}%)")
    print(f"ATTIRE: {len(att_df)} photos, {sum(att_y)} keeps ({sum(att_y)/len(att_df)*100:.1f}%)")

    # M5 baseline scores
    print("Computing M5 baseline scores...")
    sam_m5_scores, _ = run_model_m5(sam_df)
    att_m5_scores, _ = run_model_m5(att_df)

    # SigLIP embeddings
    print("Extracting / loading SigLIP embeddings...")
    sam_emb = extract_or_load_siglip_embeddings(
        sam_df, sam_out, cache_dir / "sam_siglip_embeddings.npz"
    )
    att_emb = extract_or_load_siglip_embeddings(
        att_df, att_out, cache_dir / "attire_siglip_embeddings.npz"
    )

    all_reports: List[str] = []

    # =========================================================================
    # Protocol (i): Cross-dataset Train on SAM, Test on ATTIRE
    # =========================================================================
    print("\nRunning Protocol (i): Train on SAM, Test on ATTIRE...")
    clf_i = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=args.seed)
    clf_i.fit(sam_emb, sam_y)
    att_t1 = clf_i.predict_proba(att_emb)[:, 1]
    att_t2 = 0.7 * to_rank_pct(att_t1) + 0.3 * to_rank_pct(att_m5_scores)

    res_i = [
        evaluate_taste_metrics(att_df, att_y, att_t1, "T1 (Taste)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(att_df, att_y, att_t2, "T2 (Blend)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(att_df, att_y, att_m5_scores, "M5 (Baseline)", args.n_bootstraps, args.seed),
        compute_random_metrics(att_df, att_y, args.n_bootstraps, args.seed),
    ]
    all_reports.append(format_results_table("Protocol (i): Cross-Dataset (Train SAM → Test ATTIRE)", res_i))

    # Generate Contact Sheet for Protocol (i)
    contact_path = Path(args.contact_sheet)
    generate_protocol_i_contact_sheet(att_df, att_out, att_t1, contact_path)
    print(f"Generated Protocol (i) contact sheet: {contact_path}")

    # =========================================================================
    # Protocol (ii): Cross-dataset Train on ATTIRE, Test on SAM
    # =========================================================================
    print("Running Protocol (ii): Train on ATTIRE, Test on SAM...")
    clf_ii = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=args.seed)
    clf_ii.fit(att_emb, att_y)
    sam_t1 = clf_ii.predict_proba(sam_emb)[:, 1]
    sam_t2 = 0.7 * to_rank_pct(sam_t1) + 0.3 * to_rank_pct(sam_m5_scores)

    res_ii = [
        evaluate_taste_metrics(sam_df, sam_y, sam_t1, "T1 (Taste)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(sam_df, sam_y, sam_t2, "T2 (Blend)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(sam_df, sam_y, sam_m5_scores, "M5 (Baseline)", args.n_bootstraps, args.seed),
        compute_random_metrics(sam_df, sam_y, args.n_bootstraps, args.seed),
    ]
    all_reports.append(format_results_table("Protocol (ii): Cross-Dataset (Train ATTIRE → Test SAM)", res_ii))

    # =========================================================================
    # Protocol (iii): Within-dataset 5-Fold Cross-Validation
    # =========================================================================
    print("Running Protocol (iii): 5-Fold Cross-Validation within SAM and ATTIRE...")

    def run_5fold_oof(df, emb, y, m5_sc):
        bounds = get_5_fold_boundaries(df)
        oof_t1 = np.zeros(len(df))
        for k in range(5):
            test_idx = list(range(bounds[k], bounds[k + 1]))
            train_idx = [i for i in range(len(df)) if i not in test_idx]
            fold_clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=args.seed)
            fold_clf.fit(emb[train_idx], y[train_idx])
            oof_t1[test_idx] = fold_clf.predict_proba(emb[test_idx])[:, 1]
        oof_t2 = 0.7 * to_rank_pct(oof_t1) + 0.3 * to_rank_pct(m5_sc)
        return oof_t1, oof_t2

    sam_oof_t1, sam_oof_t2 = run_5fold_oof(sam_df, sam_emb, sam_y, sam_m5_scores)
    res_iii_sam = [
        evaluate_taste_metrics(sam_df, sam_y, sam_oof_t1, "T1 (Taste)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(sam_df, sam_y, sam_oof_t2, "T2 (Blend)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(sam_df, sam_y, sam_m5_scores, "M5 (Baseline)", args.n_bootstraps, args.seed),
        compute_random_metrics(sam_df, sam_y, args.n_bootstraps, args.seed),
    ]
    all_reports.append(format_results_table("Protocol (iii-a): Within-Dataset 5-Fold CV (SAM)", res_iii_sam))

    att_oof_t1, att_oof_t2 = run_5fold_oof(att_df, att_emb, att_y, att_m5_scores)
    res_iii_att = [
        evaluate_taste_metrics(att_df, att_y, att_oof_t1, "T1 (Taste)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(att_df, att_y, att_oof_t2, "T2 (Blend)", args.n_bootstraps, args.seed),
        evaluate_taste_metrics(att_df, att_y, att_m5_scores, "M5 (Baseline)", args.n_bootstraps, args.seed),
        compute_random_metrics(att_df, att_y, args.n_bootstraps, args.seed),
    ]
    all_reports.append(format_results_table("Protocol (iii-b): Within-Dataset 5-Fold CV (ATTIRE)", res_iii_att))

    # Print markdown summary
    final_md = "\n".join(all_reports)
    print("\n" + final_md)

    # Save summary report to /tmp
    report_path = Path("/tmp/taste_experiment_report.md")
    report_path.write_text(final_md)
    print(f"Saved full report to {report_path}")


if __name__ == "__main__":
    main()
