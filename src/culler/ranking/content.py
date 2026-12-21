"""
Ranking by what a photo shows: a simple model over the aesthetic model's description of
each photo (CLIP), trained on the keeps of earlier shoots in the taste library.

Each shoot's descriptions are compared with that shoot's own average, so it learns
"what this photographer keeps within a shoot" rather than "which shoots they like".
Tested on six shoots (each predicted from the other five), adding it to the face
numbers raised the photographer's keeps among 20 automatic picks from 32 to 42 of 120.
"""

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from culler.ranking.personalize import MIN_BACKGROUND_KEEPS, make_logistic_regression

STRENGTH = 1e-4  # strong regularisation: 768 numbers, a few hundred keeps


def _centred(vectors: np.ndarray, shoots: Sequence[str]) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float64)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    shoots = np.asarray(shoots)
    for s in np.unique(shoots):
        rows = shoots == s
        v[rows] -= v[rows].mean(axis=0)
    return v


def content_scores(
    names: Sequence[str],
    vectors: np.ndarray,
    train_vectors: np.ndarray,
    train_keep: np.ndarray,
    train_shoots: Sequence[str],
) -> Optional[Dict[str, float]]:
    """{name: score, higher = more like earlier keeps}; None without enough earlier keeps."""
    keeps = int(np.sum(train_keep))
    if len(names) < 2 or keeps < MIN_BACKGROUND_KEEPS or len(train_keep) - keeps < MIN_BACKGROUND_KEEPS:
        return None
    x_train = _centred(train_vectors, train_shoots)
    scale = x_train.std() or 1.0
    model = make_logistic_regression(STRENGTH, class_weight="balanced", max_iter=2000)
    if not isinstance(model, LogisticRegression):  # pragma: no cover
        return None
    model.fit(x_train / scale, np.asarray(train_keep, dtype=int))
    current = _centred(vectors, ["this shoot"] * len(names)) / scale
    return dict(zip(names, model.decision_function(current).astype(float)))
