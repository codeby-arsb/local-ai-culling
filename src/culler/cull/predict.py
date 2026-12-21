"""
The model's guess for every photo, "good" or "not good", relearned from the
photographer's corrections as they cull.

It starts from what earlier shoots taught it (face numbers and what photos show),
then trains a small model on this shoot's decisions so far and leans on it more as
decisions add up. Replaying six shoots with known keeps, learning from corrections
raised the share of "good" guesses that were keeps from 28% to 34% and the share of
keeps it caught from 25% to 31%: it helps, but most guesses still need checking.
"""

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from culler.cull.moments import KEEP, REJECT

MIN_DECISIONS = 15  # before this, the share of good photos comes from earlier shoots
FULL_TRUST = 80  # decisions after which this shoot's own model counts fully


def _standard(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() or 1.0)


class Guesser:
    def __init__(
        self,
        names: Sequence[str],
        base_scores: Dict[str, float],
        features: Optional[np.ndarray],
        earlier_keep_rate: float,
    ):
        """
        base_scores: from earlier shoots (missing = average). features: one row per photo
        for learning within the shoot, or None. earlier_keep_rate: share of keeps before.
        """
        self.names = list(names)
        self.base = _standard(np.array([base_scores.get(n, np.nan) for n in self.names], dtype=float))
        self.base = np.nan_to_num(self.base)
        self.features = features
        self.rate = float(np.clip(earlier_keep_rate, 0.02, 0.9))

    def guess(self, decisions: Dict[str, str]) -> Dict[str, Dict[str, float]]:
        """{name: {"good": 0/1, "score": float}} given the decisions so far."""
        index = {n: i for i, n in enumerate(self.names)}
        seen = [(index[n], d == KEEP) for n, d in decisions.items() if n in index and d in (KEEP, REJECT)]
        score = self.base
        rate = self.rate
        if seen:
            rows = np.array([i for i, _ in seen])
            kept = np.array([k for _, k in seen], dtype=int)
            if len(seen) >= MIN_DECISIONS:
                rate = 0.7 * kept.mean() + 0.3 * self.rate
            if self.features is not None and 0 < kept.sum() < len(kept):
                model = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=500)
                model.fit(self.features[rows], kept)
                trust = min(1.0, len(seen) / FULL_TRUST)
                score = self.base * (1 - 0.5 * trust) + _standard(model.decision_function(self.features)) * trust
        threshold = np.quantile(score, 1 - float(np.clip(rate, 0.02, 0.9)))
        return {n: {"good": int(s >= threshold), "score": round(float(s), 3)} for n, s in zip(self.names, score)}


def learning_features(vectors: Optional[np.ndarray], face_numbers: np.ndarray) -> np.ndarray:
    """What the photos show (centred on this shoot) next to the face numbers."""
    faces = np.nan_to_num(np.asarray(face_numbers, dtype=float))
    faces = (faces - faces.mean(axis=0)) / (faces.std(axis=0) + 1e-9)
    if vectors is None:
        return faces
    v = np.asarray(vectors, dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    v -= v.mean(axis=0)
    v /= v.std() or 1.0
    return np.hstack([v, 3 * faces])
