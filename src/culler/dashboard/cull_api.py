"""The moment-by-moment culling page (/cull) and its API."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import rawpy
from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from culler.ai.aesthetic import load_vectors
from culler.cull import final_set as fin
from culler.cull import moments as mo
from culler.cull.predict import Guesser, learning_features
from culler.ranking.personalize import FEATURE_NAMES as FACE_FEATURES
from culler.cull.ratings import copy_keepers, rate_originals

logger = logging.getLogger(__name__)
router = APIRouter()
KEEPERS_FOLDER = "KEEP"
SET_FOLDER = "FINAL"


class Decision(BaseModel):
    decisions: Dict[str, str]
    active_ms: float = Field(default=0.0, ge=0, le=3_600_000)
    ai_guess: Optional[List[str]] = None  # the photos the model marked good, if it showed a guess


class Finish(BaseModel):
    stars: int = Field(ge=1, le=5)
    which: Literal["liked", "set"] = "liked"


class Target(BaseModel):
    target: int = Field(ge=1)
    pool: Literal["liked", "all"] = "liked"  # all: every photo not rejected, no culling first


class SetChoice(BaseModel):
    frames: List[str]  # the group's photos, so a stale page cannot change another group
    chosen: List[str]
    reviewed: bool = True
    active_ms: float = Field(default=0.0, ge=0, le=3_600_000)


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
        return _error("This folder has no analysed shoot yet. Run main.py on it first.", 404)
    try:
        shoot = json.loads((output_dir / "session.json").read_text(encoding="utf-8")).get("dataset_name")
    except (OSError, ValueError):
        shoot = None
    return {
        "shoot": shoot or output_dir.name,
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
        "moment": min(body.decisions),
        "undo": mo.UNDONE in body.decisions.values(),
        "active_ms": round(body.active_ms),
        **({} if body.ai_guess is None or mo.UNDONE in body.decisions.values() else {
            "ai_agreed": set(body.ai_guess) == {fn for fn, d in body.decisions.items() if d == mo.KEEP},
        }),
    })
    return {"saved": len(body.decisions)}


@router.get("/api/cull/full/{filename}")
def full_size(filename: str):
    """Full-size picture for zooming: the photo itself, or the JPEG stored inside a RAW file."""
    row = mo.known_photos(_output_dir()).get(filename)
    source = Path(row["Source Path"]) if row and row.get("Source Path") else None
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


# --- the model's guesses ---------------------------------------------------------

_guessers: Dict[str, Guesser] = {}


def _guesser() -> Optional[Guesser]:
    """Built once per shoot: what earlier shoots taught, ready to relearn from this one."""
    output_dir = _output_dir()
    key = str(output_dir.resolve())
    if key not in _guessers:
        server = _server()
        library = server._taste_library()
        rows = library.training_rows(exclude_shoot=server._SHOOT_ID) if library else None
        if not server.has_enough_background(rows):
            return None
        features_df = server.load_pipeline_features(output_dir)
        names = features_df["filename"].astype(str).tolist()
        vectors = server.photo_vectors_by_name(output_dir)
        stacked = np.stack([vectors[n] for n in names]) if vectors and all(n in vectors for n in names) else None
        faces = features_df.reindex(columns=list(FACE_FEATURES)).apply(pd.to_numeric, errors="coerce").to_numpy()
        _guessers[key] = Guesser(
            names, server.scores_from_earlier_shoots(output_dir),
            learning_features(stacked, faces), float(rows["is_keep"].astype(int).mean()),
        )
    return _guessers[key]


@router.get("/api/cull/guesses")
def guesses():
    """The model's good/not-good guess for every photo, learned from the decisions so far."""
    guesser = _guesser()
    if guesser is None:
        return {"available": False, "guesses": {},
                "message": "No guesses yet: the taste library needs at least 20 keeps from earlier shoots."}
    output_dir = _output_dir()
    decisions = _server()._latest_feedback_decisions(output_dir)
    learned_from = sum(d in (mo.KEEP, mo.REJECT) for d in decisions.values())
    return {"available": True, "learned_from": learned_from, "guesses": guesser.guess(decisions),
            "agreement": mo.agreement(output_dir)}


# --- the final set -----------------------------------------------------------------


def _pool_frames(pool: str) -> List[Dict[str, Any]]:
    """
    The photos a set is chosen from, in capture order, with their burst number:
    'liked' = the ones kept while culling; 'all' = every photo except rejects (by
    the analysis or by the photographer).
    """
    output_dir = _output_dir()
    moments = mo.load_moments(output_dir, _server()._latest_feedback_decisions(output_dir))
    analysis = {fn: row.get("Decision") for fn, row in mo.known_photos(output_dir).items()}

    def wanted(frame):
        if pool == "liked":
            return frame["decision"] == mo.KEEP
        return frame["decision"] != mo.REJECT and analysis.get(frame["filename"]) != "REJECT"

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
    frames = _pool_frames(pool)
    by_name = {f["filename"]: f for f in frames}
    state = fin.load_set(_output_dir(), list(by_name))
    if state is None:
        return {"liked": liked, "set": None}
    grouped = {n for g in state["groups"] for n in g["frames"]}
    return {
        "liked": liked,
        "set": {
            "pool": pool,
            "target": state["target"],
            "new_keepers": len(set(by_name) - grouped),
            "groups": [
                {
                    "reviewed": bool(g["reviewed"]),
                    "frames": [
                        {**by_name[n], "decision": mo.KEEP if n in g["chosen"] else mo.REJECT,
                         "suggested": n in g["suggested"]}
                        for n in g["frames"]
                    ],
                }
                for g in state["groups"]
            ],
        },
    }


@router.get("/api/cull/set")
def get_set():
    return _set_payload()


@router.post("/api/cull/set/suggest")
def suggest_set(body: Target):
    """Suggests a varied set of about `target` liked photos; replaces an earlier set."""
    frames = _pool_frames(body.pool)
    if not frames:
        return _error("No keepers yet." if body.pool == "liked" else "No photos to choose from.", 400)
    names = [f["filename"] for f in frames]
    bursts = [f["burst"] for f in frames]
    vectors, from_model = _photo_vectors(names)
    scores = _server().scores_from_earlier_shoots(_output_dir())
    target = min(body.target, len(names))
    suggested = fin.suggest(
        names, bursts, [scores.get(n, np.nan) for n in names], vectors if from_model else None, target
    )
    groups = fin.group_lookalikes(names, bursts, vectors, suggested)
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


@router.post("/api/cull/set/choose")
def choose(body: SetChoice):
    """Saves which photos of one look-alike group are in the set."""
    output_dir = _output_dir()
    state = fin.load_set(output_dir, [f["filename"] for f in _pool_frames(_saved_pool())])
    group = next((g for g in (state or {"groups": []})["groups"] if g["frames"] == body.frames), None)
    if group is None or not set(body.chosen) <= set(body.frames):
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
    return {"saved": True}


# --- handing over ------------------------------------------------------------------


def _keepers_and_others(which: str):
    output_dir = _output_dir()
    decisions = _server()._latest_feedback_decisions(output_dir)
    wanted = {fn for fn, d in decisions.items() if d == mo.KEEP}
    if which == "set":
        pool = [f["filename"] for f in _pool_frames(_saved_pool())]
        wanted = set(fin.chosen_names(fin.load_set(output_dir, pool)))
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
    folder = _output_dir() / (SET_FOLDER if body.which == "set" else KEEPERS_FOLDER)
    try:
        return {**copy_keepers(keepers, folder, body.stars), "folder": str(folder.resolve())}
    except OSError as e:
        return _error(str(e), 500)
