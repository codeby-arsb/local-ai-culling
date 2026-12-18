"""The moment-by-moment culling page (/cull) and its API."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict

import rawpy
from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from culler.cull import moments as mo
from culler.cull.ratings import copy_keepers, rate_originals

logger = logging.getLogger(__name__)
router = APIRouter()
KEEPERS_FOLDER = "KEEP"


class Decision(BaseModel):
    decisions: Dict[str, str]
    active_ms: float = Field(default=0.0, ge=0, le=3_600_000)


class Finish(BaseModel):
    stars: int = Field(ge=1, le=5)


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
        "undo": mo.UNDONE in body.decisions.values(),
        "active_ms": round(body.active_ms),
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


def _keepers_and_others():
    output_dir = _output_dir()
    decisions = _server()._latest_feedback_decisions(output_dir)
    keepers: Dict[str, Path] = {}
    others: Dict[str, Path] = {}
    for fn, row in mo.known_photos(output_dir).items():
        if row.get("Source Path"):
            (keepers if decisions.get(fn) == mo.KEEP else others)[fn] = Path(row["Source Path"])
    return keepers, others


@router.post("/api/cull/rate-originals")
def rate(body: Finish):
    keepers, others = _keepers_and_others()
    if not keepers:
        return _error("No keepers yet.", 400)
    try:
        return rate_originals(keepers.values(), others.values(), body.stars)
    except OSError as e:
        return _error(f"Could not write the ratings: {e}", 500)


@router.post("/api/cull/copy-keepers")
def copy(body: Finish):
    keepers, _ = _keepers_and_others()
    if not keepers:
        return _error("No keepers yet.", 400)
    folder = _output_dir() / KEEPERS_FOLDER
    try:
        return {**copy_keepers(keepers, folder, body.stars), "folder": str(folder.resolve())}
    except OSError as e:
        return _error(str(e), 500)
