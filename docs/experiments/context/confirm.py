"""
The confirmation test, fixed before looking: distraction weights learned on the first shoots
only, added at half strength, on shoots never used for it. Reads the taste library only.

python docs/experiments/context/confirm.py --learn ID=FOUND.jsonl ... --test ID=FOUND.jsonl ...
"""

import argparse

import numpy as np
from evaluate import CLUTTER, LIBRARY_FEATURES, fit_model, read, standard, suggest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIZES = (10, 20, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--skip", nargs="*", default=[], help="shoot ids to leave out, such as duplicates")
    ap.add_argument("--weight", type=float, default=.5)
    a = ap.parse_args()
    learn, test = ([x.split("=", 1) for x in xs] for xs in (a.learn, a.test))
    d, v = read(learn + test)
    keep = ~d.shoot.isin(a.skip).values
    d, v = d[keep].reset_index(drop=True), v[keep]
    centred = v.copy()
    for s in d.shoot.unique():
        centred[d.shoot == s] -= centred[d.shoot == s].mean(0)
    has = d.has_subject.notna().values
    rel = d[CLUTTER].groupby(d.shoot).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).values
    first = d.shoot.isin([s for s, _ in learn]).values & has
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=2000))
    model.fit(rel[first], d.y[first])
    rng, runs = np.random.default_rng(0), 400
    total = {"now": np.zeros(4), "with": np.zeros(4), "random": np.zeros((runs, 4))}
    print("shoot: keeps in 10, 20, 40 picks, and AUC")
    for shoot, _ in test:
        i, other = np.where((d.shoot == shoot).values & has)[0], (d.shoot != shoot).values
        y, k = d.y.values[i], centred[other].std()
        content = LogisticRegression(C=1e-4, class_weight="balanced", max_iter=2000).fit(centred[other] / k, d.y[other])
        now = standard(standard(fit_model(d[other], d.y[other], LIBRARY_FEATURES).score(d.iloc[i]))
                       + standard(content.decision_function(centred[i] / k)))
        clutter = standard(model.decision_function(rel[i]))
        names, bursts = d.fn.values[i].tolist(), d.burst.values[i].astype(str)

        def measure(score):
            picks = [set(suggest(names, bursts, score, v[i], n)) for n in SIZES]
            return np.array([*(sum(q for f, q in zip(names, y) if f in p) for p in picks), roc_auc_score(y, score)])

        before, after = measure(now), measure(now + a.weight * clutter)
        total["now"] += before
        total["with"] += after
        for r in range(runs):
            total["random"][r] += measure(now + a.weight * rng.permutation(clutter))
        print(f"  {d.name[i[0]]:28} {len(i)} photos, {y.sum()} keeps | now {before.round(3)} | with {after.round(3)}"
              f" | distractions alone AUC {roc_auc_score(y, clutter):.3f}")
    n = np.array([1, 1, 1, len(test)])
    print("  all: now", (total["now"] / n).round(3), "with", (total["with"] / n).round(3))
    print("  random numbers instead: mean", (total["random"].mean(0) / n).round(3),
          "| as good or better:", (total["random"] >= total["with"]).mean(0).round(3))


if __name__ == "__main__":
    main()
