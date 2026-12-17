#!/usr/bin/env python3
"""
Taste-learning experiment: can the model predict the photographer's keeps?

Feature sets compared (same classifier for all: imputer -> scaler -> balanced L2 logistic regression):
  face7       the 7 facial/expression features used by culler.ranking today (baseline)
  clip        CLIP ViT-B/32 image embedding
  dino        DINOv2 ViT-S/14 image embedding
  clip+face7, dino+face7, clip+dino

Protocols, for each test shoot T:
  fewshot      K random keeps of T are "picks"; scores the rest of T out-of-fold with 5 burst-aware
               contiguous folds (identical to scripts/eval_ranking.py, so numbers compare with README).
  cross        train on all other shoots' full keep labels, score all of T (no picks from T at all).
  cross+fewshot   both training sets together.

Regularisation strength C is chosen only on the OTHER shoots (grouped CV), never on T.

Metrics: AUC; R@30 = share of keeps ranked in the top 30%; skip@95 = share of photos ranked below the
point that still catches 95% of keeps (photos you could skip looking at).

Usage:
  python scripts/eval_taste.py --run workspace/runs/taste_test \
      --shoot SAM="/Volumes/SSD/test_datasets/SAM_my_keeps" --shoot jalsa_6400=".../jalsa_6400_my_keeps"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from culler.ranking.personalize import FEATURE_NAMES  # noqa: E402
from scripts.eval_ranking import (  # noqa: E402
    _auc_and_recall30,
    make_fav_from_anywhere_split,
)

FEATURE_SETS = ["face7", "clip", "dino", "clip+face7", "dino+face7", "clip+dino"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
FACE7_C = 0.1  # what culler.ranking uses today


def load_shoot(run_dir: Path, keeps_dir: Path) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    df = pd.read_csv(run_dir / "classification.csv", dtype={"duplicate_group_id": str})
    df["duplicate_group_id"] = df["duplicate_group_id"].fillna("")
    keep_stems = {
        p.stem.lower() for p in keeps_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    }
    df["is_keep"] = df["filename"].map(lambda f: int(Path(str(f)).stem.lower() in keep_stems))

    npz = np.load(run_dir / "embeddings.npz")
    idx = {f: i for i, f in enumerate(npz["filenames"].tolist())}
    rows = [idx.get(f) for f in df["filename"]]
    missing = sum(r is None for r in rows)
    if missing:
        raise SystemExit(f"{run_dir}: {missing} photos have no embedding")
    emb = {k: npz[k][rows] for k in ("clip", "dino")}
    return df.reset_index(drop=True), emb


def feature_matrix(df: pd.DataFrame, emb: Dict[str, np.ndarray], fs: str) -> np.ndarray:
    parts = []
    for p in fs.split("+"):
        if p == "face7":
            f = df[FEATURE_NAMES].copy()
            f["has_face"] = f["has_face"].map(lambda v: 1.0 if str(v).lower() in ("true", "1", "1.0") else 0.0)
            parts.append(f.astype(float).to_numpy())
        else:
            parts.append(emb[p])
    return np.hstack(parts)


def make_model(c: float):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=3000),
    )


def fit_score(X_tr, y_tr, X_te, c: float) -> np.ndarray:
    m = make_model(c)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1]


def skip_at_95(y: np.ndarray, s: np.ndarray) -> float:
    """Share of photos scored below the threshold that still catches 95% of keeps."""
    keep_scores = np.sort(s[y == 1])
    if len(keep_scores) == 0:
        return float("nan")
    thr = keep_scores[int(np.floor(0.05 * len(keep_scores)))]
    return float(np.mean(s < thr))


def metrics(y, s) -> Dict[str, float]:
    auc, r30 = _auc_and_recall30(np.asarray(y), np.asarray(s))
    return {"auc": auc, "r30": r30, "skip95": skip_at_95(np.asarray(y), np.asarray(s))}


def choose_c(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Grouped (burst-aware) 5-fold CV AUC on training shoots only."""
    from sklearn.metrics import roc_auc_score

    best_c, best_auc = C_GRID[0], -1.0
    for c in C_GRID:
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            oof[te] = fit_score(X[tr], y[tr], X[te], c)
        auc = roc_auc_score(y, oof)
        if auc > best_auc:
            best_c, best_auc = c, auc
    return best_c


def fewshot(
    df, X, k, seeds, c, extra: Optional[Tuple[np.ndarray, np.ndarray]] = None
) -> List[Dict[str, float]]:
    out = []
    for sd in seeds:
        split = make_fav_from_anywhere_split(df, k=k, seed=sd)
        if split is None:
            continue
        picks, np_idx, b = split["picks"], split["non_pick_indices"], split["fold_bounds"]
        y_np = df["is_keep"].values[np_idx]
        X_np = X[np_idx]
        oof = np.zeros(len(np_idx))
        for f in range(5):
            te = np.arange(b[f], b[f + 1])
            tr = np.setdiff1d(np.arange(len(np_idx)), te)
            X_tr = np.vstack([X[picks], X_np[tr]])
            y_tr = np.concatenate([np.ones(len(picks)), np.zeros(len(tr))])
            if extra is not None:
                X_tr = np.vstack([X_tr, extra[0]])
                y_tr = np.concatenate([y_tr, extra[1]])
            oof[te] = fit_score(X_tr, y_tr, X_np[te], c)
        out.append(metrics(y_np, oof))
    return out


def summarise(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    res = {f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in keys}
    res.update({f"{k}_sd": float(np.std([r[k] for r in rows])) for k in keys})
    res["n"] = len(rows)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="folder with one subfolder per shoot")
    ap.add_argument("--shoot", action="append", required=True, help="NAME=/path/to/keeps_dir")
    ap.add_argument("--ks", default="8,16")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    args = ap.parse_args(argv)

    shoots = {}
    for spec in args.shoot:
        name, keeps = spec.split("=", 1)
        df, emb = load_shoot(args.run / name, Path(keeps))
        shoots[name] = (df, emb)
        print(f"{name}: {len(df)} photos, {int(df['is_keep'].sum())} keeps "
              f"({df['is_keep'].mean():.1%}), {df['duplicate_group_id'].nunique()} bursts")

    ks = [int(k) for k in args.ks.split(",")]
    seeds = list(range(args.seeds))
    fsets = args.feature_sets.split(",")
    results = []
    t0 = time.perf_counter()

    for test_name, (df_t, emb_t) in shoots.items():
        others = [n for n in shoots if n != test_name]
        for fs in fsets:
            X_t = feature_matrix(df_t, emb_t, fs)
            y_t = df_t["is_keep"].values
            extra = None
            c = FACE7_C
            if others:
                X_o = np.vstack([feature_matrix(shoots[n][0], shoots[n][1], fs) for n in others])
                y_o = np.concatenate([shoots[n][0]["is_keep"].values for n in others])
                g_o = np.concatenate([
                    (n + ":" + shoots[n][0]["duplicate_group_id"].astype(str)).values for n in others
                ])
                if fs != "face7":
                    c = choose_c(X_o, y_o, g_o)
                extra = (X_o, y_o)
                cross = metrics(y_t, fit_score(X_o, y_o, X_t, c))
                results.append({"test": test_name, "features": fs, "protocol": "cross", "k": 0, "C": c,
                                **{f"{m}_mean": v for m, v in cross.items()}, "n": 1})
            for k in ks:
                results.append({"test": test_name, "features": fs, "protocol": "fewshot", "k": k, "C": c,
                                **summarise(fewshot(df_t, X_t, k, seeds, c))})
                if extra is not None:
                    results.append({"test": test_name, "features": fs, "protocol": "cross+fewshot", "k": k,
                                    "C": c, **summarise(fewshot(df_t, X_t, k, seeds, c, extra))})
            print(f"  done {test_name} / {fs} (C={c}) [{time.perf_counter() - t0:.0f}s]", flush=True)

    res = pd.DataFrame(results)
    res.to_csv(args.run / "taste_results.csv", index=False)
    (args.run / "taste_results.json").write_text(json.dumps(results, indent=1))

    pd.set_option("display.width", 200)
    cols = ["test", "protocol", "k", "features", "C", "auc_mean", "auc_sd", "r30_mean", "skip95_mean"]
    print(res[[c for c in cols if c in res.columns]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
