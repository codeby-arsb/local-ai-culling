"""
Do the subject and distraction numbers help find the photographer's keeps?
Trains on all other shoots, tests on one. Reads the taste library; changes nothing.

python docs/experiments/context/evaluate.py SHOOT_ID=FOUND.jsonl [SHOOT_ID=FOUND.jsonl ...]
"""

import json
import sqlite3
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from culler.ai.aesthetic import MODEL_ID
from culler.cull.final_set import suggest
from culler.cull.moments import natural_key
from culler.ranking.personalize import LIBRARY_FEATURES, fit_model

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, photo_features  # noqa: E402

warnings.filterwarnings("ignore")
SUBJECT = [f for f in FEATURES if f not in ("others", "others_area", "edge_people", "things", "things_area", "things_near", "covered")]
CLUTTER = [f for f in FEATURES if f not in SUBJECT]


def standard(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / (v.std() + 1e-9)


def read(pairs):
    con = sqlite3.connect(f"file:{Path.home()}/.local-ai-culling/taste.db?mode=ro", uri=True)
    rows, vectors = [], []
    for sid, name, fn, keep, burst, feats, vec in con.execute(
        "select p.shoot_id,s.name,p.filename,p.decision='KEEP',p.burst,p.features,v.vector from photos p "
        "join shoots s using(shoot_id) join vectors v on v.shoot_id=p.shoot_id and v.filename=p.filename and v.model=?",
            (MODEL_ID,)):
        feats = json.loads(feats)
        rows.append({**{k: feats.get(k) for k in LIBRARY_FEATURES}, "shoot": sid, "name": name, "fn": fn,
                     "y": int(keep or 0), "burst": burst or fn})
        vectors.append(np.frombuffer(vec, np.float16).astype(float))
    d, v = pd.DataFrame(rows), np.stack(vectors)
    order = sorted(range(len(d)), key=lambda i: (d.shoot[i], natural_key(d.fn[i])))
    d, v = d.iloc[order].reset_index(drop=True), v[order]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    context = {(s, r["name"]): photo_features(r) for s, p in pairs for r in map(json.loads, open(p, encoding="utf-8"))}
    extra = pd.DataFrame([context.get(k, {}) for k in zip(d.shoot, d.fn)], columns=FEATURES, dtype=float)
    return pd.concat([d, extra], axis=1), v


def main():
    pairs = [a.split("=", 1) for a in sys.argv[1:]]
    d, v = read(pairs)
    centred = v.copy()
    for s in d.shoot.unique():
        centred[d.shoot == s] -= centred[d.shoot == s].mean(0)
    has = d.has_subject.notna().values
    totals, folds = defaultdict(lambda: defaultdict(list)), {}
    for shoot, _ in pairs:
        test, other = (d.shoot == shoot).values & has, (d.shoot != shoot).values
        i, y = np.where(test)[0], d.y.values[test]
        k = centred[other].std()
        faces = standard(fit_model(d[other], d.y[other], LIBRARY_FEATURES).score(d.iloc[i]))
        content = standard(LogisticRegression(C=1e-4, class_weight="balanced", max_iter=2000)
                           .fit(centred[other] / k, d.y[other]).decision_function(centred[i] / k))
        now = standard(faces + content)
        rel = d[FEATURES].groupby(d.shoot).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).values
        train = other & has
        tries = {"now": now}
        for label, names in (("subject", SUBJECT), ("clutter", CLUTTER), ("subject+clutter", FEATURES)):
            cols = [FEATURES.index(n) for n in names]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=2000))
            score = standard(m.fit(rel[train][:, cols], d.y[train]).decision_function(rel[i][:, cols]))
            tries[f"{label} alone"] = score
            for w in (.5, 1.0):
                tries[f"now + {w} {label}"] = now + w * score
        folds[shoot] = tries
        names, bursts = d.fn.values[i].tolist(), d.burst.values[i].astype(str)
        kept_bursts = set(bursts[y == 1])
        for label, score in tries.items():
            r = totals[label]
            r["auc"].append(round(roc_auc_score(y, score), 3))
            for n in (10, 20, 40):
                picks = set(suggest(names, bursts, score, v[i], n))
                r[f"keeps@{n}"].append(sum(yy for f, yy in zip(names, y) if f in picks))
                r[f"moments@{n}"].append(sum(b in kept_bursts for f, b in zip(names, bursts) if f in picks))
            hit = n = 0
            for _, g in pd.DataFrame({"b": bursts, "y": y, "s": score}).groupby("b"):
                if len(g) > 1 and g.y.sum() == 1:
                    n, hit = n + 1, hit + g.y.values[g.s.values.argmax()]
            r["frame"].append(f"{hit}/{n}")
        print(d.name[i[0]], len(i), "photos", y.sum(), "keeps")
    print(pd.DataFrame({k: {m: (r if m in ("auc", "frame") else [sum(r), *r]) for m, r in t.items()} for k, t in totals.items()}).T.to_string())
    print("\nEach number on its own (AUC, 0.5 = no use):")
    print(pd.DataFrame({f: {s[:6]: round(roc_auc_score(d.y[(d.shoot == s) & has], d.loc[(d.shoot == s) & has, f]), 2)
                            for s, _ in pairs} for f in FEATURES}).T.to_string())


if __name__ == "__main__":
    main()
