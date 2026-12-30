"""The moment-by-moment culling page (/cull) and its API."""

import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import rawpy
from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from culler.ai.aesthetic import load_vectors
from culler.ai.emotion import add_second_look, second_look
from culler.cull import final_set as fin
from culler.cull import moments as mo
from culler.cull.ratings import copy_keepers, rate_originals
from culler.dashboard.home import Folder, folder_id, shoot_name
from culler.engine.models import twin_name
from culler.taste.library import match_keeps

logger = logging.getLogger(__name__)
router = APIRouter()
KEEPERS_FOLDER = "KEEP"
SET_FOLDER = "FINAL"
GOOD_FOLDER = "GOOD"
FOLDERS = {"liked": KEEPERS_FOLDER, "set": SET_FOLDER, "good": GOOD_FOLDER}


class Decision(BaseModel):
    decisions: Dict[str, str]
    active_ms: float = Field(default=0.0, ge=0, le=3_600_000)


class Finish(BaseModel):
    stars: int = Field(ge=1, le=5)
    which: Literal["liked", "set", "good"] = "liked"


class Target(BaseModel):
    target: int = Field(ge=1)
    pool: Literal["liked", "all"] = "liked"  # all: every photo not rejected, no culling first


class SetChoice(BaseModel):
    frames: List[str]  # the group's photos, so a stale page cannot change another group
    chosen: List[str]
    reviewed: bool = True
    active_ms: float = Field(default=0.0, ge=0, le=3_600_000)
    moved: Optional[str] = None  # the one photo this is about, when it was dragged
    undone: bool = False


class Top(BaseModel):
    n: Optional[int] = Field(default=None, ge=0)  # None: back to every good photo
    lift: List[str] = []
    drop: List[str] = []


def _server():
    # feedback_server includes this router, so it cannot be imported at the top.
    from culler.dashboard import feedback_server

    return feedback_server


def _output_dir() -> Path:
    return Path(_server()._OUTPUT_DIR)


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"message": message}, status_code=status)


@router.get("/cull")
def cull_page():
    page = Path(__file__).parent / "templates" / "cull.html"
    return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@router.get("/api/cull/moments")
def get_moments():
    output_dir = _output_dir()
    if not (output_dir / "final_export.csv").exists():
        return _error("This folder has no analysed shoot yet. Choose your photos on the home page.", 404)
    return {
        "id": folder_id(output_dir),
        "shoot": shoot_name(output_dir),
        "summary": mo.summarise(output_dir),
        "moments": mo.load_moments(output_dir, _server()._latest_feedback_decisions(output_dir)),
        "active_seconds": mo.active_seconds(output_dir),
    }


@router.post("/api/cull/decide")
def decide(body: Decision):
    """Saves the decision for every frame of one moment."""
    output_dir = _output_dir()
    photos = mo.known_photos(output_dir)
    unknown = [fn for fn in body.decisions if fn not in photos]
    if unknown or not body.decisions:
        return _error(f"Unknown photo: {unknown[0]}" if unknown else "No photos given.", 400)
    if not set(body.decisions.values()) <= {mo.KEEP, mo.REJECT, mo.UNDONE}:
        return _error("Decisions must be KEEP, REJECT or UNDONE.", 400)

    each_ms = body.active_ms / len(body.decisions)
    _server().save_decisions(
        [(fn, photos[fn].get("Decision") or "", dec) for fn, dec in body.decisions.items()], each_ms
    )
    mo.add_timing(output_dir, {
        "at": datetime.now().isoformat(timespec="seconds"),
        "photos": len(body.decisions),
        "kept": sum(d == mo.KEEP for d in body.decisions.values()),
        "undo": mo.UNDONE in body.decisions.values(),
        "active_ms": round(body.active_ms),
    })
    return {"saved": len(body.decisions)}


@router.get("/api/cull/full/{filename}")
def full_size(filename: str):
    """Full-size picture for zooming: the photo itself, or a RAW file's JPEG (beside it, else inside it)."""
    row = mo.known_photos(_output_dir()).get(filename)
    source = Path(row["Source Path"]) if row and row.get("Source Path") else None
    if row and row.get("JPEG Path") and Path(row["JPEG Path"]).is_file():
        source = Path(row["JPEG Path"])  # some RAW files only hold a small preview
    if source is None or not source.is_file():
        return _server().serve_image(filename, mode="preview")
    if source.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return FileResponse(source)
    try:
        with rawpy.imread(str(source)) as raw:
            thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            return Response(bytes(thumb.data), media_type="image/jpeg")
    except Exception as e:
        logger.warning(f"No full-size preview inside {filename}: {e}")
    return _server().serve_image(filename, mode="preview")


# --- the final set -----------------------------------------------------------------


def _pool_frames(pool: str, aside: bool = False) -> List[Dict[str, Any]]:
    """
    The photos a set is chosen from, in capture order, with their burst number:
    'liked' = the ones kept while culling; 'all' = every photo except rejects (by
    the analysis or by the photographer), or with aside also those of the analysis.
    """
    output_dir = _output_dir()
    moments = mo.load_moments(output_dir, _server()._latest_feedback_decisions(output_dir))
    analysis = {fn: row.get("Decision") for fn, row in mo.known_photos(output_dir).items()}

    def wanted(frame):
        if pool == "liked":
            return frame["decision"] == mo.KEEP
        return frame["decision"] != mo.REJECT and (aside or analysis.get(frame["filename"]) != "REJECT")

    return [
        {**frame, "burst": str(i)}
        for i, moment in enumerate(moments) for frame in moment["frames"]
        if wanted(frame)
    ]


def _saved_pool() -> str:
    try:
        state = json.loads((_output_dir() / ".internal" / fin.SET_FILENAME).read_text(encoding="utf-8"))
        return "all" if state.get("pool") == "all" else "liked"
    except (OSError, ValueError, AttributeError):
        return "liked"


def _photo_vectors(names: List[str]):
    """(vectors, whether they come from the optional model); plain tiny thumbnails otherwise."""
    server, output_dir = _server(), _output_dir()
    previews = [server._find_preview_file(output_dir, n) for n in names]
    saved = load_vectors(output_dir / ".internal")
    if all(p is not None and p.name in saved for p in previews):
        return np.stack([saved[p.name] for p in previews]), True
    tiny = []
    for path in previews:
        try:
            with Image.open(path) as img:
                img.draft("RGB", (64, 64))
                tiny.append(np.asarray(img.convert("RGB").resize((8, 8)), dtype=np.float32).ravel())
        except (OSError, AttributeError):
            tiny.append(np.zeros(192, dtype=np.float32))
    return np.stack(tiny), False


def _set_payload() -> Dict[str, Any]:
    liked = len(_pool_frames("liked"))
    pool = _saved_pool()
    frames = _pool_frames(pool, aside=True)
    by_name = {f["filename"]: f for f in frames}
    state = fin.load_set(_output_dir(), list(by_name))
    why = mo.reject_reasons(_output_dir()) if pool == "all" else {}
    if state is None:
        return {"liked": liked, "set": None}
    grouped = {n for g in state["groups"] for n in g["frames"]}
    return {
        "liked": liked,
        "set": {
            "pool": pool,
            "target": state["target"],
            "sorted": "order" in state,
            "ranked": fin.ranked_good(state) if "order" in state else [],
            "top": state.get("top"),
            "best": fin.best_checked(state),
            "new_keepers": len(set(by_name) - grouped),
            "groups": [
                {
                    "reviewed": bool(g["reviewed"]),
                    "frames": [
                        {**by_name[n], "decision": mo.KEEP if n in g["chosen"] else mo.REJECT,
                         "suggested": n in g["suggested"], "why": why.get(n),
                         # Of the photos set aside, these are the likeliest to be good after all.
                         "doubtful": why.get(n) == "blurry" and bool(by_name[n]["faces"])}
                        for n in g["frames"]
                    ],
                }
                for g in state["groups"]
            ],
        },
    }


def _scored(frames: List[Dict[str, Any]], pool: str = "all"):
    """(names, bursts, scores, vectors or None) of these photos."""
    names = [f["filename"] for f in frames]
    bursts = [f["burst"] for f in frames]
    vectors, from_model = _photo_vectors(names)
    scores = _server().scores_from_earlier_shoots(_output_dir())
    scores = {n: scores.get(n, np.nan) for n in names}
    if pool == "all":  # only checked for picking from a whole shoot
        scores = add_second_look(scores, dict(zip(names, bursts)), second_look(_output_dir()))
    # Tiny thumbnails cannot tell whether two photos show the same scene; bursts can.
    return names, bursts, [scores[n] for n in names], vectors if from_model else None


def _pick(frames: List[Dict[str, Any]], target: int, pool: str = "all"):
    names, bursts, scores, vectors = _scored(frames, pool)
    return names, bursts, vectors, fin.suggest(names, bursts, scores, vectors, target)


@router.get("/api/cull/set")
def get_set():
    return _set_payload()


@router.post("/api/cull/set/suggest")
def suggest_set(body: Target):
    """Suggests a varied set of about `target` liked photos; replaces an earlier set."""
    frames = _pool_frames(body.pool)
    if not frames:
        return _error("No keepers yet." if body.pool == "liked" else "No photos to choose from.", 400)
    target = min(body.target, len(frames))
    names, bursts, vectors, suggested = _pick(frames, target, body.pool)
    times = mo.capture_times(_output_dir())
    groups = fin.group_lookalikes(names, bursts, vectors, suggested, [times.get(n, np.nan) for n in names])
    picked = set(suggested)
    fin.save_set(_output_dir(), {
        "pool": body.pool,
        "target": target,
        "groups": [
            {
                "frames": g,
                "suggested": [n for n in g if n in picked],
                "chosen": [n for n in g if n in picked],
                # Groups without a pick are only there to be browsed, not checked.
                "reviewed": not any(n in picked for n in g),
            }
            for g in groups
        ],
    })
    return _set_payload()


@router.post("/api/cull/set/sort")
def sort_shoot():
    """
    Splits the whole shoot into good and not good, and remembers the order from best to
    worst. What the photographer said about photos in an earlier set still counts.
    """
    output_dir = _output_dir()
    frames, everything = _pool_frames("all"), [f["filename"] for f in _pool_frames("all", aside=True)]
    if not frames:
        return _error("No photos to choose from.", 400)
    before = fin.load_set(output_dir, everything) if _saved_pool() == "all" else None
    yes, no = fin.corrections(before)
    names, bursts, scores, vectors = _scored(frames)
    order = fin.in_order(names, bursts, scores, vectors)
    good = set(order[:max(1, round(len(everything) * fin.GOOD_SHARE))])
    times = mo.capture_times(output_dir)
    groups = fin.group_lookalikes(
        names, bursts, vectors, [n for n in names if n in good], [times.get(n, np.nan) for n in names])
    aside = [n for n in everything if n not in set(names)]
    place = {n: i for i, n in enumerate(everything)}
    groups = sorted(groups + [[n] for n in aside], key=lambda g: place[g[0]])
    top = (before or {}).get("top")
    if before and "order" not in before and yes and all(g["reviewed"] for g in before["groups"]):
        # A finished set from before photos were sorted stays the photos to use.
        top = {"n": len(yes), "lift": sorted(yes), "drop": []}
    state = {
        "pool": "all",
        "target": len(good),
        "order": order + aside,
        "top": top,
        "groups": [
            {
                "frames": g,
                # Photos they chose themselves are theirs, not the tool's, and rank first.
                # Those they turned down stay marked as such, also below the line.
                "suggested": [n for n in g if (n in good or n in no) and n not in yes],
                "chosen": [n for n in g if n in yes or (n in good and n not in no)],
                "reviewed": not any(n in good for n in g) or any(n in yes or n in no for n in g),
            }
            for g in groups
        ],
    }
    fin.shrink_if_few(state)
    fin.save_set(output_dir, state)
    return _set_payload()


def _sorted_state() -> Optional[Dict[str, Any]]:
    state = fin.load_set(_output_dir(), [f["filename"] for f in _pool_frames(_saved_pool(), aside=True)])
    return state if state and "order" in state else None


@router.post("/api/cull/set/check")
def check_next():
    """The scenes to ask the photographer about next, best first."""
    state = _sorted_state()
    if state is None:
        return _error("Your photos are not sorted yet. Reload the page.", 409)
    names = fin.next_to_check(state)
    fin.save_set(_output_dir(), state)
    return {**_set_payload(), "check": names}


@router.post("/api/cull/set/checked")
def checked():
    """After a round of checking: calls fewer photos good when the best scenes had few keepers."""
    state = _sorted_state()
    if state is None:
        return _error("Your photos are not sorted yet. Reload the page.", 409)
    fin.shrink_if_few(state)
    fin.save_set(_output_dir(), state)
    return _set_payload()


@router.post("/api/cull/set/top")
def set_top(body: Top):
    """How many of the good photos to use, and which were put in or taken out by hand."""
    output_dir = _output_dir()
    state = _sorted_state()
    if state is None:
        return _error("Your photos are not sorted yet. Reload the page.", 409)
    state["top"] = None
    if body.n is not None:
        good = set(fin.chosen_names(state))
        drop = [n for n in body.drop if n in good]
        state["top"] = {
            "n": min(body.n, len(good) - len(set(drop))),
            "lift": [n for n in body.lift if n in good and n not in drop], "drop": drop,
        }
    fin.save_set(output_dir, state)
    return _set_payload()


@router.post("/api/cull/set/choose")
def choose(body: SetChoice):
    """Saves which photos of one look-alike group are in the set."""
    output_dir = _output_dir()
    state = fin.load_set(output_dir, [f["filename"] for f in _pool_frames(_saved_pool(), aside=True)])
    group = next((g for g in (state or {"groups": []})["groups"] if g["frames"] == body.frames), None)
    if group is None or not {*body.chosen, *([body.moved] if body.moved else [])} <= set(body.frames):
        return _error("Your keepers changed in the meantime. Reload the page.", 409)
    group["chosen"] = [n for n in group["frames"] if n in set(body.chosen)]
    group["reviewed"] = body.reviewed
    fin.save_set(output_dir, state)
    fin.log_choice(output_dir, {
        "at": datetime.now().isoformat(timespec="seconds"),
        "frames": group["frames"],
        "suggested": group["suggested"],
        "chosen": group["chosen"],
        "reviewed": body.reviewed,
        "active_ms": round(body.active_ms),
    })
    if body.moved:  # says nothing about the look-alikes left where they were
        used = [body.moved] if body.moved in group["chosen"] else []
        _server().learn_from_group([body.moved], [body.moved], used, not body.undone)
    else:
        _server().learn_from_group(group["frames"], group["suggested"], group["chosen"], body.reviewed)
    return {"saved": True}


@router.get("/api/cull/like/{filename}")
def more_like(filename: str, n: int = 24):
    """The photos of the shoot that look most like this one, closest first."""
    names = [f["filename"] for f in _pool_frames("all")]
    if filename not in names:
        names.append(filename)
    if filename not in mo.known_photos(_output_dir()):
        return _error("That photo is not in this shoot.", 404)
    vectors, _ = _photo_vectors(names)
    return {"like": fin.most_alike(names, vectors, filename, max(1, min(n, 60)))}


# --- learning from a shoot culled elsewhere -------------------------------------------


@router.post("/api/cull/teach")
def teach(body: Folder):
    """
    Learns from a folder holding copies of the photos the photographer kept. First compares
    them with what the tool would have picked, which is a fair test: picks for a shoot
    never use what is known about that shoot.
    """
    output_dir = _output_dir()
    keeps_dir = Path(body.path.strip().strip("'\"")).expanduser()
    if not body.path.strip() or not keeps_dir.is_dir():
        return _error("That folder can't be found. If it's on an external drive, is the drive connected?", 400)
    photos = list(mo.known_photos(output_dir))
    keeps = set(match_keeps(photos, keeps_dir))
    if not keeps:
        return _error("None of the photos in that folder belong to this shoot. "
                      "They are matched by file name, so renamed copies are not found.", 400)
    if len(keeps) == len(photos):
        return _error("Every photo of this shoot is in that folder. Choose a folder with only the ones you kept.", 400)
    frames = _pool_frames("all")
    target = min(20, len(frames))
    picks = _pick(frames, target)[3] if frames else []
    library = _server()._taste_library()
    if library is None:
        return _error("Learning is switched off (taste.enabled in config.yml).", 400)
    from culler.taste.__main__ import import_shoot  # imports the server, so not at the top

    _, matched = import_shoot(output_dir, keeps_dir, library, shoot_name(output_dir))
    return {
        "photos": len(photos), "kept": matched, "picked": len(picks),
        "agreed": len(keeps & set(picks)), "expected": round(len(picks) * len(keeps) / len(photos)),
        "shoots": sum(s.keeps > 0 for s in library.shoots()),
    }


# --- handing over ------------------------------------------------------------------


def _keepers_and_others(which: str):
    output_dir = _output_dir()
    decisions = _server()._latest_feedback_decisions(output_dir)
    wanted = {fn for fn, d in decisions.items() if d == mo.KEEP}
    if which != "liked":
        state = fin.load_set(output_dir, [f["filename"] for f in _pool_frames(_saved_pool(), aside=True)])
        wanted = set(fin.top_names(state) if which == "set" else fin.chosen_names(state))
    keepers: Dict[str, Path] = {}
    others: Dict[str, Path] = {}
    for fn, row in mo.known_photos(output_dir).items():
        if row.get("Source Path"):
            (keepers if fn in wanted else others)[fn] = Path(row["Source Path"])
    return keepers, others


@router.post("/api/cull/rate-originals")
def rate(body: Finish):
    keepers, others = _keepers_and_others(body.which)
    if not keepers:
        return _error("No keepers yet.", 400)
    try:
        return rate_originals(keepers.values(), others.values(), body.stars)
    except OSError as e:
        return _error(f"Could not write the ratings: {e}", 500)


@router.post("/api/cull/copy-keepers")
def copy(body: Finish):
    keepers, _ = _keepers_and_others(body.which)
    if not keepers:
        return _error("No keepers yet.", 400)
    photos = mo.known_photos(_output_dir())
    for fn in list(keepers):
        jpeg = photos[fn].get("JPEG Path")
        if jpeg:
            keepers[twin_name(fn, jpeg)] = Path(jpeg)
    folder = _output_dir() / FOLDERS[body.which]
    try:
        return {**copy_keepers(keepers, folder, body.stars), "folder": str(folder.resolve())}
    except OSError as e:
        return _error(str(e), 500)


@router.post("/api/cull/show-folder")
def show_folder(body: Finish):
    """Opens the folder with the copies in Finder, Explorer or the like."""
    folder = _output_dir() / FOLDERS[body.which]
    if not folder.is_dir():
        return _error("Copy the photos first.", 400)
    try:
        if sys.platform == "win32":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
    except OSError as e:
        return _error(f"Could not open the folder: {e}", 500)
    return {"opened": str(folder)}
