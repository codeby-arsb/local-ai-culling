"""Ranking by what photos show, learned from earlier shoots in the taste library."""

import numpy as np
import pandas as pd

from culler.ranking.content import content_scores
from culler.taste.library import TasteLibrary


def _shoot(rng, n, keeps, direction):
    vectors = rng.normal(size=(n, 16))
    vectors[:keeps] += direction
    return vectors


def test_learns_what_keeps_look_like():
    rng = np.random.default_rng(0)
    direction = np.zeros(16)
    direction[3] = 4.0
    train = np.vstack([_shoot(rng, 60, 20, direction), _shoot(rng, 60, 20, direction)])
    keep = np.array(([1] * 20 + [0] * 40) * 2)
    shoots = ["a"] * 60 + ["b"] * 60
    current = _shoot(rng, 30, 10, direction)
    names = [f"n{i}" for i in range(30)]
    scores = content_scores(names, current, train, keep, shoots)
    top = sorted(scores, key=scores.get, reverse=True)[:10]
    assert len(set(top) & set(names[:10])) >= 8


def test_needs_enough_earlier_keeps():
    rng = np.random.default_rng(1)
    assert content_scores(["a", "b"], rng.normal(size=(2, 4)), rng.normal(size=(30, 4)), np.array([1] * 5 + [0] * 25), ["s"] * 30) is None


def test_library_stores_vectors_for_labelled_photos(tmp_path):
    library = TasteLibrary(tmp_path)
    features = pd.DataFrame({"filename": ["a.jpg", "b.jpg", "c.jpg"], "smile_mean": [0.1, 0.2, 0.3]})
    library.add_shoot("s1", "One", features)
    library.import_keeps("s1", ["a.jpg"])
    stored = library.add_vectors("s1", "m", {"a.jpg": np.ones(4), "b.jpg": np.zeros(4), "other.jpg": np.ones(4)})
    assert stored == 2
    vectors, keep, shoots = library.training_vectors("m")
    assert vectors.shape == (2, 4) and sorted(keep.tolist()) == [0, 1] and set(shoots) == {"s1"}
    assert library.training_vectors("m", exclude_shoot="s1")[0].shape[0] == 0
    assert library.training_vectors("another model")[0].shape[0] == 0
    library.forget_shoot("s1")
    with library._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == 0
