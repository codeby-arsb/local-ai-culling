"""Turns an analysed shoot into an ordered list of moments for the culling page."""

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from culler.ai.emotion import rescued

KEEP = "KEEP"
REJECT = "REJECT"
UNDONE = "UNDONE"  # takes back an earlier decision
MAX_FACES = 4  # face close-ups shown per frame


def natural_key(name: str) -> List[Tuple[int, Any]]:
    """Sorts 'IMG 2' before 'IMG 10'."""
    return [(0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.split(r"(\d+)", name) if p]


def _faces(meta: Dict[str, Any]) -> List[List[float]]:
    """The largest faces, left to right, as [x1, y1, x2, y2] fractions of the photo."""
    image = meta.get("image") or {}
    w, h = image.get("width"), image.get("height")
    if not w or not h:
        return []
    largest = sorted(meta.get("faces") or [], key=lambda f: -(f.get("area_pct") or 0))[:MAX_FACES]
    boxes = [f["coords"] for f in largest if len(f.get("coords") or []) == 4]
    return sorted([[round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)] for x1, y1, x2, y2 in boxes])


_shoot_cache: Dict[str, Tuple[int, List[List[Dict[str, Any]]]]] = {}


def _shoot_frames(output_dir: Path) -> List[List[Dict[str, Any]]]:
    """
    Every moment's frames in order, without decisions. Read once per analysis: a large
    shoot has thousands of small metadata files, and the page asks after every step.
    """
    export_csv = output_dir / "final_export.csv"
    written = export_csv.stat().st_mtime_ns  # the last file an analysis writes about photos
    cached = _shoot_cache.get(str(export_csv))
    if cached and cached[0] == written:
        return cached[1]

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for name, row in known_photos(output_dir).items():
        meta_path = output_dir / ".internal" / "metadata" / f"{name}.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        image = meta.get("image") or {}
        groups.setdefault(row.get("Duplicate Group") or f"single:{name}", []).append({
            "filename": name,
            "width": image.get("width") or 3,
            "height": image.get("height") or 2,
            "faces": _faces(meta),
            "_time": meta.get("capture_time") or "",
        })

    all_timed = all(fr["_time"] for frames in groups.values() for fr in frames)

    def order(frame):
        return (frame["_time"] if all_timed else "", natural_key(frame["filename"]))

    moments = [sorted(frames, key=order) for frames in groups.values()]
    moments.sort(key=lambda frames: order(frames[0]))
    _shoot_cache.clear()  # one shoot is open at a time
    _shoot_cache[str(export_csv)] = (written, moments)
    return moments


def capture_times(output_dir: Path) -> Dict[str, float]:
    """{filename: when it was taken, in seconds}, for photos that say so."""
    times = {}
    for frames in _shoot_frames(output_dir):
        for fr in frames:
            try:
                times[fr["filename"]] = datetime.fromisoformat(fr["_time"]).timestamp()
            except (ValueError, OSError, OverflowError):
                continue
    return times


def load_moments(output_dir: Path, decisions: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Moments in capture order (filename order for outputs analysed before capture time was
    saved), each with its frames. decisions holds the latest decision per filename.
    """
    def frame(fr):
        decision = decisions.get(fr["filename"])
        return {**{k: v for k, v in fr.items() if k != "_time"},
                "decision": decision if decision in (KEEP, REJECT) else None}

    return [{"frames": [frame(fr) for fr in frames]} for frames in _shoot_frames(output_dir)]


def known_photos(output_dir: Path) -> Dict[str, Dict[str, str]]:
    """{filename: its final_export.csv row}."""
    with open(output_dir / "final_export.csv", newline="", encoding="utf-8") as f:
        return {row["Filename"]: row for row in csv.DictReader(f)}


# What the photographer reads for each reason the analysis can give for a reject.
REJECT_WORDS = (("softer", "blurry"), ("Eyes closed", "eyes closed"), ("black", "too dark"), ("white", "too bright"))


def reject_reasons(output_dir: Path) -> Dict[str, str]:
    """{filename: why it stays set aside}: what the analysis set aside, without what the second look brought back."""
    back = rescued(output_dir)
    return {fn: why for fn, why in set_aside(output_dir).items() if fn not in back}


def set_aside(output_dir: Path) -> Dict[str, str]:
    """{filename: why the analysis set it aside}, in words for the photographer."""
    return {
        fn: next((words for sign, words in REJECT_WORDS if sign in (row.get("Reasons") or "")), "clear fault")
        for fn, row in known_photos(output_dir).items() if row.get("Decision") == "REJECT"
    }


def summarise(output_dir: Path) -> Dict[str, Any]:
    """What is in the shoot: people, groups, and what the analysis set aside and why."""
    rows = known_photos(output_dir).values()
    faces = [int(float(r["Face Count"])) for r in rows if r.get("Face Count")]
    times = sorted(fr["_time"] for frames in _shoot_frames(output_dir) for fr in frames if fr["_time"])
    return {
        "alone": sum(n == 1 for n in faces),
        "few": sum(2 <= n <= 4 for n in faces),
        "group": sum(n >= 5 for n in faces),
        "no_face": sum(n == 0 for n in faces),
        "from": times[0] if times else None,
        "to": times[-1] if times else None,
        "aside": [{"filename": fn, "why": why} for fn, why in reject_reasons(output_dir).items()],
    }


# --- timing ----------------------------------------------------------------------

TIMING_FILENAME = "cull_timing.jsonl"


def add_timing(output_dir: Path, entry: Dict[str, Any]) -> None:
    with open(output_dir / ".internal" / TIMING_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def active_seconds(output_dir: Path) -> float:
    """Time spent deciding so far; the page leaves out breaks longer than 30 seconds."""
    total = 0.0
    try:
        lines = (output_dir / ".internal" / TIMING_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0.0
    for line in lines:
        try:
            total += float(json.loads(line)["active_ms"])
        except (ValueError, KeyError, TypeError):
            continue
    return round(total / 1000, 1)
