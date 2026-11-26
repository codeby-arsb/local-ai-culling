#!/usr/bin/env python3
"""
Regression check for culler.ranking against Stage 3e 'favourites-from-anywhere' baselines.
Reports both all non-pick photos (unchanged protocol) and REVIEW-only non-pick photos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from culler.ranking.__main__ import load_pipeline_features  # noqa: E402
from culler.ranking.personalize import FEATURE_NAMES, fit_model  # noqa: E402

EXPECTED_BASELINES = {
    ("shoot_a", 8): {"auc_mean": 0.647, "r30_mean": 0.510},
    ("shoot_a", 16): {"auc_mean": 0.697, "r30_mean": 0.573},
    ("shoot_b", 8): {"auc_mean": 0.569, "r30_mean": 0.345},
    ("shoot_b", 16): {"auc_mean": 0.580, "r30_mean": 0.355},
}


def natural_filename_key(fn: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", fn or "")]


def get_5_fold_boundaries(
    df: pd.DataFrame, group_col: str = "duplicate_group_id"
) -> List[int]:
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
        candidates = [
            c
            for c in valid_cuts
            if c > last_c and (4 - k) <= (len(valid_cuts) - valid_cuts.index(c) - 1)
        ]
        if not candidates:
            raise ValueError(f"Cannot find valid cut for fold {k}")
        best_c = min(candidates, key=lambda c: abs(c - target))
        cuts.append(best_c)
        last_c = best_c

    return [0] + cuts + [n]


def load_dataset(output_dir: Path, keeps_dir: Path) -> pd.DataFrame:
    df = load_pipeline_features(output_dir).copy()
    keep_names = {p.name for p in keeps_dir.iterdir() if p.is_file()}
    df["is_keep"] = df["filename"].astype(str).isin(keep_names).astype(int)
    df["duplicate_group_id"] = df["duplicate_group_id"].fillna("").astype(str)
    return df.reset_index(drop=True)


def make_fav_from_anywhere_split(
    feat_df: pd.DataFrame,
    k: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    is_keep = feat_df["is_keep"].values
    keep_indices = np.where(is_keep == 1)[0]
    if len(keep_indices) <= k:
        return None

    rng = np.random.RandomState(seed)
    picks = np.sort(rng.choice(keep_indices, size=k, replace=False))
    pick_set = set(int(i) for i in picks)
    pick_gids = {
        str(feat_df.iloc[i]["duplicate_group_id"])
        for i in picks
        if str(feat_df.iloc[i]["duplicate_group_id"]) != ""
    }

    non_pick_indices: List[int] = []
    for idx in range(len(feat_df)):
        if idx in pick_set:
            continue
        gid = str(feat_df.iloc[idx]["duplicate_group_id"])
        if gid and gid in pick_gids:
            continue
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
        "non_pick_indices": np.array(non_pick_indices, dtype=int),
        "fold_bounds": bounds,
    }


def _auc_and_recall30(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    auc = float(roc_auc_score(y_true, scores))
    n = len(y_true)
    n_keeps = int(np.sum(y_true))
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    top30_k = max(1, int(round(0.30 * n)))
    k_in_30 = int(np.sum(y_true[ranks < top30_k]))
    r30 = float(k_in_30 / n_keeps) if n_keeps > 0 else 0.0
    return auc, r30


def evaluate_protocol(
    feat_df: pd.DataFrame,
    dataset_name: str,
    ks: List[int],
    seeds: List[int],
) -> List[Dict[str, Any]]:
    X_all = feat_df[FEATURE_NAMES].copy()
    if "has_face" in X_all.columns:
        X_all["has_face"] = X_all["has_face"].astype(float)

    cls_all = (
        feat_df["classification"].astype(str).values
        if "classification" in feat_df.columns
        else np.array(["REVIEW"] * len(feat_df))
    )

    rows: List[Dict[str, Any]] = []
    for k in ks:
        aucs_all: List[float] = []
        r30s_all: List[float] = []
        aucs_rev: List[float] = []
        r30s_rev: List[float] = []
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

            auc_a, r30_a = _auc_and_recall30(y_np, oof_scores)
            aucs_all.append(auc_a)
            r30s_all.append(r30_a)

            rev_mask = cls_all[np_idx] == "REVIEW"
            y_rev = y_np[rev_mask]
            if len(np.unique(y_rev)) >= 2:
                auc_r, r30_r = _auc_and_recall30(y_rev, oof_scores[rev_mask])
                aucs_rev.append(auc_r)
                r30s_rev.append(r30_r)

        exp = EXPECTED_BASELINES.get((dataset_name, k), {})
        rows.append(
            {
                "dataset": dataset_name,
                "k": k,
                "valid_seeds": valid_seeds,
                "auc_mean": float(np.mean(aucs_all)) if aucs_all else float("nan"),
                "auc_std": float(np.std(aucs_all)) if aucs_all else float("nan"),
                "share_auc_gt_05": float(np.mean([a > 0.5 for a in aucs_all])) if aucs_all else 0.0,
                "r30_mean": float(np.mean(r30s_all)) if r30s_all else float("nan"),
                "r30_std": float(np.std(r30s_all)) if r30s_all else float("nan"),
                "review_auc_mean": float(np.mean(aucs_rev)) if aucs_rev else float("nan"),
                "review_auc_std": float(np.std(aucs_rev)) if aucs_rev else float("nan"),
                "review_share_auc_gt_05": float(np.mean([a > 0.5 for a in aucs_rev])) if aucs_rev else 0.0,
                "review_r30_mean": float(np.mean(r30s_rev)) if r30s_rev else float("nan"),
                "review_r30_std": float(np.std(r30s_rev)) if r30s_rev else float("nan"),
                "exp_auc": exp.get("auc_mean"),
                "exp_r30": exp.get("r30_mean"),
            }
        )
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regression check for culler.ranking on v2 outputs."
    )
    parser.add_argument("--shoot-a-output", default="path/to/shoot_a/output")
    parser.add_argument("--shoot-a-keeps", default="path/to/shoot_a/keeps")
    parser.add_argument("--shoot-b-output", default="path/to/shoot_b/output")
    parser.add_argument("--shoot-b-keeps", default="path/to/shoot_b/keeps")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    a_df = load_dataset(Path(args.shoot_a_output), Path(args.shoot_a_keeps))
    b_df = load_dataset(Path(args.shoot_b_output), Path(args.shoot_b_keeps))

    seeds = list(range(20))
    ks = [8, 16]
    all_rows = evaluate_protocol(a_df, "shoot_a", ks, seeds) + evaluate_protocol(
        b_df, "shoot_b", ks, seeds
    )

    print(
        "| Dataset | K | Seeds | All Non-Pick AUC | Exp AUC (Δ) | Share >0.5 | All R@30% | Exp R@30% (Δ) | REVIEW-Only AUC | REVIEW Share >0.5 | REVIEW R@30% |"
    )
    print(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in all_rows:
        d_auc = (r["auc_mean"] - r["exp_auc"]) if r["exp_auc"] is not None else 0.0
        d_r30 = (r["r30_mean"] - r["exp_r30"]) if r["exp_r30"] is not None else 0.0
        print(
            f"| {r['dataset']} | {r['k']} | {r['valid_seeds']} | "
            f"{r['auc_mean']:.3f} ± {r['auc_std']:.3f} | "
            f"{r['exp_auc']:.3f} ({d_auc:+.3f}) | "
            f"{r['share_auc_gt_05']:.0%} | "
            f"{r['r30_mean']:.3f} ± {r['r30_std']:.3f} | "
            f"{r['exp_r30']:.3f} ({d_r30:+.3f}) | "
            f"{r['review_auc_mean']:.3f} ± {r['review_auc_std']:.3f} | "
            f"{r['review_share_auc_gt_05']:.0%} | "
            f"{r['review_r30_mean']:.3f} ± {r['review_r30_std']:.3f} |"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
