"""Turns an analysed shoot into an ordered list of moments for the culling page."""

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def load_moments(output_dir: Path, decisions: Dict[str, str]) -> List[Dict[str, Any]]:
    """
    Moments in capture order (filename order for outputs analysed before capture time was
    saved), each with its frames. decisions holds the latest decision per filename.
    """
    with open(output_dir / "final_export.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        name = row["Filename"]
        meta_path = output_dir / ".internal" / "metadata" / f"{name}.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        image = meta.get("image") or {}
        decision = decisions.get(name)
        frame = {
            "filename": name,
            "width": image.get("width") or 3,
            "height": image.get("height") or 2,
            "faces": _faces(meta),
            "decision": decision if decision in (KEEP, REJECT) else None,
            "_time": meta.get("capture_time") or "",
        }
        groups.setdefault(row.get("Duplicate Group") or f"single:{name}", []).append(frame)

    all_timed = all(fr["_time"] for frames in groups.values() for fr in frames)

    def order(frame):
        return (frame["_time"] if all_timed else "", natural_key(frame["filename"]))

    moments = [sorted(frames, key=order) for frames in groups.values()]
    moments.sort(key=lambda frames: order(frames[0]))
    return [
        {"frames": [{k: v for k, v in fr.items() if k != "_time"} for fr in frames]}
        for frames in moments
    ]


def known_photos(output_dir: Path) -> Dict[str, Dict[str, str]]:
    """{filename: its final_export.csv row}."""
    with open(output_dir / "final_export.csv", newline="", encoding="utf-8") as f:
        return {row["Filename"]: row for row in csv.DictReader(f)}


# --- timing ----------------------------------------------------------------------

TIMING_FILENAME = "cull_timing.jsonl"


def add_timing(output_dir: Path, entry: Dict[str, Any]) -> None:
    with open(output_dir / ".internal" / TIMING_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def agreement(output_dir: Path) -> Dict[str, int]:
    """How often the model's guess matched the photographer's latest decision, per moment."""
    latest: Dict[str, bool] = {}
    try:
        lines = (output_dir / ".internal" / TIMING_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        moment = entry.get("moment")
        if entry.get("undo"):
            latest.pop(moment, None)
        elif "ai_agreed" in entry:
            latest[moment] = bool(entry["ai_agreed"])
    return {"agreed": sum(latest.values()), "moments": len(latest)}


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
