"""
"Suggest my set": narrows the photos you liked down to about as many as you would use.

The suggestion takes at most one photo per burst while it can, prefers photos unlike
the ones already taken, and breaks ties with a score. On six shoots with known keepers,
"one per burst" did nearly all the work (188 of 519 kept moments found, against 154 for
the best scores alone and 194 with photo similarity), so it is a starting point for the
photographer, not a verdict.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

SET_FILENAME = "final_set.json"
CHOICES_FILENAME = "final_set_choices.jsonl"
MAX_LOOKALIKES = 6  # photos on one screen
SIMILARITY_WEIGHT = 4.0


def _similarities(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity after removing what all these photos share (place, light)."""
    v = np.asarray(vectors, dtype=np.float64)
    v = v - v.mean(axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return v @ v.T


def most_alike(names: Sequence[str], vectors: np.ndarray, photo: str, n: int) -> List[str]:
    """The n photos that look most like one photo, closest first."""
    at = list(names).index(photo)
    order = np.argsort(-_similarities(vectors)[at], kind="stable")
    return [names[i] for i in order if i != at][:n]


def suggest(
    names: Sequence[str],
    bursts: Sequence[str],
    scores: Sequence[float],
    vectors: Optional[np.ndarray],
    target: int,
) -> List[str]:
    """Picks target photos; vectors (one row per photo) may be None."""
    n = len(names)
    if target >= n:
        return list(names)
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64))
    s = (s - s.mean()) / (s.std() or 1.0)
    burst = np.array([str(b) for b in bursts])
    similar = np.clip(_similarities(vectors), 0, 1) if vectors is not None else np.zeros((n, n))
    closeness = np.zeros(n)
    taken: List[int] = []
    for _ in range(target):
        value = s - SIMILARITY_WEIGHT * closeness
        value[taken] = -np.inf
        best = int(np.argmax(value))
        taken.append(best)
        # A second frame of a burst only comes once every burst has one.
        closeness = np.maximum(closeness, np.where(burst == burst[best], 100.0, similar[best]))
    return [names[i] for i in sorted(taken)]


def group_lookalikes(
    names: Sequence[str], bursts: Sequence[str], vectors: np.ndarray, suggested: Sequence[str]
) -> List[List[str]]:
    """
    One group per suggested photo, holding the unused photos most like it (burst-mates
    first), at most MAX_LOOKALIKES per group. Photos that find no room get groups of their own.
    """
    index = {name: i for i, name in enumerate(names)}
    similar = _similarities(vectors)
    burst = [str(b) for b in bursts]
    groups = {name: [name] for name in suggested}
    waiting = [n for n in names if n not in groups]

    def closeness(photo: str, pick: str) -> float:
        i, j = index[photo], index[pick]
        return similar[i, j] + (10.0 if burst[i] == burst[j] else 0.0)

    pairs = sorted(((closeness(w, g), w, g) for w in waiting for g in groups), reverse=True)
    placed = set()
    for _, photo, pick in pairs:
        if photo not in placed and len(groups[pick]) < MAX_LOOKALIKES:
            groups[pick].append(photo)
            placed.add(photo)
    result = [sorted(g, key=index.get) for g in groups.values()]
    rest = [n for n in waiting if n not in placed]
    result += [rest[i:i + MAX_LOOKALIKES] for i in range(0, len(rest), MAX_LOOKALIKES)]
    return sorted(result, key=lambda g: index[g[0]])


# --- saving ----------------------------------------------------------------------


def save_set(output_dir: Path, state: Dict[str, Any]) -> None:
    path = output_dir / ".internal" / SET_FILENAME
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(state), encoding="utf-8")
    os.replace(part, path)


def load_set(output_dir: Path, liked: Sequence[str]) -> Optional[Dict[str, Any]]:
    """The saved set without photos that are no longer liked, or None."""
    try:
        state = json.loads((output_dir / ".internal" / SET_FILENAME).read_text(encoding="utf-8"))
        groups = state["groups"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    still = set(liked)
    for group in groups:
        for key in ("frames", "suggested", "chosen"):
            group[key] = [n for n in group[key] if n in still]
    state["groups"] = [g for g in groups if g["frames"]]
    return state


def chosen_names(state: Optional[Dict[str, Any]]) -> List[str]:
    return [n for g in (state or {}).get("groups", []) for n in g["chosen"]]


def log_choice(output_dir: Path, entry: Dict[str, Any]) -> None:
    """Keeps every 'these, not those' choice, so later versions can learn from them."""
    with open(output_dir / ".internal" / CHOICES_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
