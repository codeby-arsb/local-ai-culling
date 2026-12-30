#!/usr/bin/env python3
"""
Would "Check the best 20" have found the shoots with few keepers?

Replays every finished shoot of the taste library, ranked by what the other shoots taught
(without the optional emotion and checklist marks, and with photos set aside as blurry).
A scene counts as liked when any of its photos was kept. Reads the library, never writes it.

Usage:
  python scripts/eval_few_keepers.py [--library ~/.local-ai-culling/taste.db]

Exits with 1 when a shoot that was flagged had a higher keep rate than one that was not.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from culler.ai.aesthetic import MODEL_ID  # noqa: E402
from culler.cull import final_set as fin  # noqa: E402
from culler.ranking.content import content_scores  # noqa: E402
from culler.ranking.personalize import has_enough_background, rank_photos  # noqa: E402
from culler.taste.library import LIBRARY_FILENAME, default_library_dir  # noqa: E402


def load(path: Path):
    """(photos of finished shoots, their vectors)"""
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """SELECT s.shoot_id, s.name, p.filename, p.burst, p.features, p.decision, v.vector
               FROM photos p JOIN shoots s USING (shoot_id) JOIN vectors v USING (shoot_id, filename)
               WHERE s.complete AND v.model = ? ORDER BY s.added_at, p.rowid""", (MODEL_ID,)
        ).fetchall()
    finally:
        conn.close()
    photos = pd.DataFrame([
        {**json.loads(features), "shoot_id": sid, "shoot": name, "filename": fn, "duplicate_group_id": burst,
         "is_keep": int(decision == "KEEP"), "rejected": decision == "REJECT"}
        for sid, name, fn, burst, features, decision, _ in rows
    ])
    vectors = np.array([np.frombuffer(r[-1], dtype=np.float16) for r in rows], dtype=np.float32)
    return photos, vectors


def standard(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return (v - v.mean()) / (v.std() or 1.0)


def replay(photos: pd.DataFrame, vectors: np.ndarray, shoot_id: str):
    here = (photos["shoot_id"] == shoot_id).to_numpy()
    shoot, others = photos[here], photos[~here]
    names = shoot["filename"].tolist()
    if not has_enough_background(others):
        return None
    ranked, _ = rank_photos(shoot.drop(columns="is_keep"), picks=[], background=others)
    faces = dict(zip(ranked["filename"], ranked["score"].astype(float)))
    content = content_scores(names, vectors[here], vectors[~here], others["is_keep"].to_numpy(), others["shoot_id"].to_numpy())
    scores = standard([faces[n] for n in names]) + (standard([content[n] for n in names]) if content else 0)
    bursts = [b or f"alone {i}" for i, b in enumerate(shoot["duplicate_group_id"])]
    order = fin.in_order(names, bursts, scores, vectors[here])
    good = set(order[:max(1, round(len(names) * fin.GOOD_SHARE))])
    kept, rejected = set(shoot.loc[shoot["is_keep"] == 1, "filename"]), set(shoot.loc[shoot["rejected"], "filename"])
    state = {"order": order, "groups": [
        {"frames": g, "suggested": [n for n in g if n in good], "chosen": [n for n in g if n in good],
         "reviewed": not any(n in good for n in g)}
        for g in fin.group_lookalikes(names, bursts, vectors[here], [n for n in names if n in good])
    ]}
    row = {"shoot": shoot["shoot"].iloc[0], "photos": len(names), "kept": len(kept), "rate": len(kept) / len(names),
           "liked": None, "few": False, "keeps in third": len(good & kept), "rejects in third": len(good & rejected)}
    if fin.best_checked(state):
        checking = set(fin.next_to_check(state))
        for g in state["groups"]:
            if checking & set(g["frames"]):
                g.update(chosen=[n for n in g["frames"] if n in kept], reviewed=True)
        row.update({k: fin.best_checked(state)[k] for k in ("liked", "few")})
    checked = len(set(fin.chosen_names(state)) & kept)
    fin.shrink_if_few(state)
    now = set(fin.chosen_names(state))
    return {**row, "good after": len(now), "keeps before cut": checked, "keeps after cut": len(now & kept),
            "rejects after cut": len(now & rejected)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", type=Path, default=default_library_dir() / LIBRARY_FILENAME)
    path = ap.parse_args(argv).library.expanduser()
    if not path.is_file():
        raise SystemExit(f"No taste library at {path}")
    photos, vectors = load(path)
    if photos.empty:
        raise SystemExit("No finished shoot with photo descriptions in this library.")
    rows = [r for s in photos["shoot_id"].unique() if (r := replay(photos, vectors, s))]
    if not rows:
        raise SystemExit("The other shoots hold too few keeps to rank a shoot.")
    table = pd.DataFrame(rows).sort_values("rate")
    print(table.round({"rate": 2}).to_string(index=False))
    asked = table[table["liked"].notna()]
    flagged, fine = asked[asked["few"]], asked[~asked["few"].astype(bool)]
    ok = flagged.empty or fine.empty or flagged["rate"].max() < fine["rate"].min()
    print(f"\n{len(flagged)} of {len(asked)} shoots flagged as having few keepers: "
          + ("they had the lowest keep rates." if ok else "NOT the ones with the lowest keep rates."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
