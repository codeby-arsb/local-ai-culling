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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SET_FILENAME = "final_set.json"
CHOICES_FILENAME = "final_set_choices.jsonl"
MAX_LOOKALIKES = 6  # photos on one screen
# Photos this alike show the same scene. On nine shoots 95% of neighbouring burst frames
# scored at least 0.90; two random photos of one shoot scored 0.66 to 0.84 on average.
SAME_SCENE = 0.90
# In one room, different people doing the same thing hours apart score up to 0.94, so
# photos that were not taken close together (or have no capture time) need more.
SAME_SCENE_LATER = 0.95
TOGETHER_SECONDS = 180
SIMILARITY_WEIGHT = 4.0
# The share of a shoot called good. On seven shoots with known keepers (7 to 35% of each
# shoot), the best third held half of the keepers and 7 in 10 of the moments with one.
GOOD_SHARE = 1 / 3
# No score can tell a weak shoot, because each compares a photo with the rest of its own shoot.
# What the photographer says about the best scenes can: on ten finished shoots the three with
# the fewest keepers (7% of the photos) had one in 3 to 7 of the best 20 scenes, the others in 9 to 15.
# shortcut: both numbers below are guesses from those same shoots, check them on new ones.
BEST = 20
FEW = 7
FEW_SHARE = 1 / 6  # the share of the photos not checked yet that is called good in a shoot with few keepers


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


def in_order(
    names: Sequence[str],
    bursts: Sequence[str],
    scores: Sequence[float],
    vectors: Optional[np.ndarray],
    target: Optional[int] = None,
) -> List[str]:
    """
    The photos in the order they would be picked, best first, all of them or the first
    target. The first 10 of the best 20 are the best 10. vectors (one row per photo) may be None.
    """
    n = len(names)
    target = n if target is None else min(target, n)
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
    return [names[i] for i in taken]


def suggest(
    names: Sequence[str],
    bursts: Sequence[str],
    scores: Sequence[float],
    vectors: Optional[np.ndarray],
    target: int,
) -> List[str]:
    """Picks target photos, listed in the order of names."""
    if target >= len(names):
        return list(names)
    taken = set(in_order(names, bursts, scores, vectors, target))
    return [n for n in names if n in taken]


def group_lookalikes(
    names: Sequence[str], bursts: Sequence[str], vectors: Optional[np.ndarray], suggested: Sequence[str],
    times: Optional[Sequence[float]] = None,
) -> List[List[str]]:
    """
    One group per suggested photo, holding the unused photos of the same scene (burst-mates
    first), at most MAX_LOOKALIKES per group. A suggested photo with nothing like it stays
    alone. The other photos are grouped by scene in the same way, only for browsing.
    vectors are the aesthetic model's descriptions; without them only burst-mates count.
    times are capture times in seconds, NaN where unknown.
    """
    index = {name: i for i, name in enumerate(names)}
    burst = np.array([str(b) for b in bursts])
    close = np.where(burst[:, None] == burst[None, :], 10.0, 0.0)
    if vectors is not None:
        v = np.asarray(vectors, dtype=np.float64)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
        look = v @ v.T
        taken = np.asarray(times if times is not None else [np.nan] * len(names), dtype=np.float64)
        together = np.abs(taken[:, None] - taken[None, :]) <= TOGETHER_SECONDS
        close += np.where(look >= np.where(together, SAME_SCENE, SAME_SCENE_LATER), look, 0.0)
    groups = {name: [name] for name in suggested}
    waiting = [n for n in names if n not in groups]

    pairs = sorted(((close[index[w], index[g]], w, g) for w in waiting for g in groups), reverse=True)
    placed = set()
    for closeness, photo, pick in pairs:
        if closeness > 0 and photo not in placed and len(groups[pick]) < MAX_LOOKALIKES:
            groups[pick].append(photo)
            placed.add(photo)
    result = [sorted(g, key=index.get) for g in groups.values()]
    rest = [n for n in waiting if n not in placed]
    while rest:
        first = index[rest[0]]
        mates = sorted((n for n in rest[1:] if close[first, index[n]] > 0), key=lambda n: -close[first, index[n]])
        group = {rest[0], *mates[:MAX_LOOKALIKES - 1]}
        result.append([n for n in rest if n in group])
        rest = [n for n in rest if n not in group]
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


# --- good and not good, then the best few of the good ones ---------------------------
# A sorted state also has "order" (every photo, best first) and "top": how many of the good
# ones are wanted, which the photographer put in ("lift") and which they took out ("drop").


def corrections(state: Optional[Dict[str, Any]]) -> Tuple[Set[str], Set[str]]:
    """(photos the photographer said are good, photos they said are not)."""
    good, bad = set(), set()
    for g in (state or {}).get("groups", []):
        chosen, suggested = set(g["chosen"]), set(g["suggested"])
        good |= chosen if g["reviewed"] and suggested else chosen - suggested
        bad |= suggested - chosen
    return good, bad


def ranked_good(state: Dict[str, Any]) -> List[str]:
    """The good photos, best first: those the photographer added, then the tool's order, then those taken out."""
    top = state.get("top") or {}
    lift, drop = set(top.get("lift", [])), set(top.get("drop", []))
    added = {n for g in state["groups"] for n in g["chosen"] if n not in g["suggested"]}
    place = {n: i for i, n in enumerate(state.get("order", []))}

    def rank(name):
        return (2 if name in drop else 0 if name in lift or name in added else 1, place.get(name, len(place)))

    return sorted(chosen_names(state), key=rank)


def top_names(state: Optional[Dict[str, Any]]) -> List[str]:
    """The photos to use: the best few when a number was given, else every chosen one."""
    if not state or not state.get("top"):
        return chosen_names(state)
    good, drop = ranked_good(state), set(state["top"]["drop"])
    return [n for n in good if n not in drop][:state["top"]["n"]]


def _has_pick(group: Dict[str, Any]) -> bool:
    return bool(group["suggested"] or group["chosen"])


def _scenes(state: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """(its best photo, the group) for every group, best first."""
    group_of = {n: i for i, g in enumerate(state["groups"]) for n in g["frames"]}
    best: Dict[int, str] = {}
    for n in state.get("order", []):
        if n in group_of:
            best.setdefault(group_of[n], n)
    return [(n, state["groups"][i]) for i, n in best.items()]


def _best_scenes(state: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """The best scenes; empty when the shoot is too small to ask about them."""
    best = _scenes(state)[:BEST]
    return best if len(best) == BEST and all(_has_pick(g) for _, g in best) else []


def _seen(group: Dict[str, Any]) -> bool:
    return bool(group["reviewed"] and _has_pick(group))


def best_checked(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What the photographer said about the best scenes, or None when there are too few to ask."""
    best = [g for _, g in _best_scenes(state)]
    if not best:
        return None
    left = sum(not g["reviewed"] for g in best)
    liked = sum(bool(g["reviewed"] and g["chosen"]) for g in best)
    return {"of": BEST, "left": left, "liked": liked, "few": not left and liked <= FEW}


def next_to_check(state: Dict[str, Any]) -> List[str]:
    """
    One photo of each scene to ask about next, best first: what is left of the best ones, then
    the next BEST. Scenes without a pick get their best photo as one.
    """
    left = [(n, g) for n, g in _best_scenes(state) if not g["reviewed"]]
    left = left or [(n, g) for n, g in _scenes(state) if not _seen(g)][:BEST]
    for name, group in left:
        if not _has_pick(group):
            group.update(suggested=[name], chosen=[name], reviewed=False)
    return [n for n, _ in left]


def shrink_if_few(state: Dict[str, Any]) -> None:
    """
    When the best scenes had few keepers, calls only a sixth of what was not checked yet good.
    What was checked or changed stays.
    """
    if not (best_checked(state) or {}).get("few"):
        return
    unseen = [(n, g) for n, g in _scenes(state) if not _seen(g) and g["chosen"] == g["suggested"]]
    good = round(sum(len(g["frames"]) for _, g in unseen) * FEW_SHARE)
    for i, (name, g) in enumerate(unseen):
        if i >= good:
            g.update(suggested=[], chosen=[], reviewed=True)
        elif not _has_pick(g):
            g.update(suggested=[name], chosen=[name], reviewed=False)


def log_choice(output_dir: Path, entry: Dict[str, Any]) -> None:
    """Keeps every 'these, not those' choice, so later versions can learn from them."""
    with open(output_dir / ".internal" / CHOICES_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
