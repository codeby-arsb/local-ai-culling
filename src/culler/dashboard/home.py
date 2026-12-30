"""The home page: choose a folder of photos, watch the analysis, open a shoot."""

import atexit
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from culler.engine.config import AppConfig
from culler.engine.io.ingestion import SUPPORTED_EXTENSIONS, pair_names
from culler.engine.io.preview import thumbnail_path_for

logger = logging.getLogger(__name__)
router = APIRouter()
MAIN_SCRIPT = Path(__file__).resolve().parents[3] / "main.py"
SOURCE_FILENAME = "source.json"  # which folder a shoot was analysed from


class Folder(BaseModel):
    path: str


class ShootRef(BaseModel):
    id: str


def _server():
    # feedback_server includes this router, so it cannot be imported at the top.
    from culler.dashboard import feedback_server

    return feedback_server


def _error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"message": message}, status_code=status)


# --- shoots ------------------------------------------------------------------------


def shoots_dir() -> Path:
    """Where new shoots are saved: $CULLER_SHOOTS_DIR, shoots.folder in config.yml, or Pictures."""
    chosen = os.environ.get("CULLER_SHOOTS_DIR") or AppConfig.get("shoots.folder")
    return Path(chosen).expanduser() if chosen else Path.home() / "Pictures" / "Local AI Culling"


def folder_id(output_dir: Path) -> str:
    return hashlib.sha256(str(Path(output_dir).resolve()).encode("utf-8")).hexdigest()[:12]


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def shoot_source(output_dir: Path) -> Optional[Path]:
    folder = _read_json(output_dir / ".internal" / SOURCE_FILENAME).get("folder")
    return Path(folder) if folder else None


def shoot_name(output_dir: Path) -> str:
    source = shoot_source(output_dir)
    return source.name if source else _read_json(output_dir / "session.json").get("dataset_name") or output_dir.name


def is_shoot(output_dir: Path) -> bool:
    return (output_dir / "session.json").is_file() and (output_dir / "final_export.csv").is_file()


def _all_shoots() -> List[Path]:
    """Finished shoots, newest first, plus the one opened from the command line."""
    try:
        found = [p for p in shoots_dir().iterdir() if p.is_dir() and is_shoot(p)]
    except OSError:
        found = []
    current = _server()._OUTPUT_DIR
    if current and is_shoot(Path(current)) and Path(current).resolve() not in [p.resolve() for p in found]:
        found.append(Path(current))
    return sorted(found, key=lambda p: (p / "session.json").stat().st_mtime, reverse=True)


def _describe(output_dir: Path) -> Dict[str, Any]:
    session, source = _read_json(output_dir / "session.json"), shoot_source(output_dir)
    state = _read_json(output_dir / ".internal" / "final_set.json")
    chosen = sum(len(g.get("chosen", [])) for g in state.get("groups", []))
    only_sorted = "order" in state and not state.get("top")
    return {
        "id": folder_id(output_dir),
        "name": shoot_name(output_dir),
        "photos": session.get("image_count"),
        "analysed": session.get("created_at"),
        "picked": 0 if only_sorted else (state.get("top") or {}).get("n", chosen),
        "good": chosen if only_sorted else 0,
        "source_missing": source is not None and not source.is_dir(),
    }


def _output_for(source: Path) -> Path:
    """The shoot already made from this folder, or a new folder name that is still free."""
    base, n = shoots_dir() / source.name, 1
    while True:
        candidate = base if n == 1 else base.with_name(f"{base.name} {n}")
        if not candidate.exists() or shoot_source(candidate) == source:
            return candidate
        n += 1


def count_photos(folder: Path) -> int:
    """Photos in a folder, a RAW and its JPEG as one (by name only, without reading the files)."""
    total = 0
    for _, _, files in os.walk(folder):
        photos = [f for f in files if not f.startswith(".") and Path(f).suffix.lower() in SUPPORTED_EXTENSIONS]
        total += len(photos) - len(pair_names(photos))
    return total


def _check_folder(text: str):
    """(folder, None) or (None, what is wrong with it)."""
    text = text.strip().strip("'\"")
    if not text:
        return None, "Choose a folder first."
    folder = Path(text).expanduser()
    if not folder.is_absolute() or not folder.is_dir():
        return None, "That folder can't be found. If it's on an external drive, is the drive connected?"
    folder, results = folder.resolve(), shoots_dir().resolve()
    if folder == results or results in folder.parents or folder in results.parents:
        return None, "That folder holds this tool's own results. Choose the folder with your photos."
    return folder, None


# --- the analysis --------------------------------------------------------------------

_COUNTED = re.compile(r"(Analysed|Aesthetic score:|Emotion score:) (\d+)/(\d+) photos.*?(?:about (\d+)s left)?\)?$")
_STEPS = (
    ("Scanning ", "Finding your photos"),
    ("Analysing ", "Looking at each photo"),
    ("Downloading ", "Downloading a model (only this once)"),
    ("Aesthetic score:", "Finding out what each photo shows"),
    ("Generating Scene", "Grouping similar photos"),
    ("Emotion score:", "Reading expressions in the best photos"),
)


class Job:
    """One main.py run in its own process, so the page stays quick and it can be stopped."""

    def __init__(self, source: Path, output_dir: Path):
        self.source, self.output_dir = source, output_dir
        self.step, self.done, self.total, self.left = "Starting", 0, 0, None
        self.state = "running"  # running, finished, stopped or failed
        self.log: deque = deque(maxlen=40)
        internal = output_dir / ".internal"
        internal.mkdir(parents=True, exist_ok=True)
        (internal / SOURCE_FILENAME).write_text(json.dumps({"folder": str(source)}), encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(MAIN_SCRIPT), "--input", str(source), "--output", str(output_dir)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            start_new_session=os.name == "posix",  # so its worker processes stop with it
        )
        self.reader = threading.Thread(target=self._follow, daemon=True)
        self.reader.start()

    def read_line(self, line: str) -> None:
        message = line.rstrip().split("]", 1)[-1].split(": ", 1)[-1] if "[" in line else line.strip()
        counted = _COUNTED.search(message)
        for start, label in _STEPS:
            if message.startswith(start) and label != self.step:
                self.step, self.done, self.total, self.left = label, 0, 0, None
        if counted:
            self.done, self.total = int(counted[2]), int(counted[3])
            self.left = int(counted[4]) if counted[4] else None

    def _follow(self) -> None:
        for line in self.process.stdout:
            self.log.append(line.rstrip())
            self.read_line(line)
        code = self.process.wait()
        if self.state == "running":
            self.state = "finished" if code == 0 and is_shoot(self.output_dir) else "failed"
            if self.state == "failed":
                logger.error("The analysis stopped with an error:\n" + "\n".join(self.log))

    def stop(self) -> None:
        if self.process.poll() is not None:
            return
        self.state = "stopped"
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGTERM)
            else:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True)
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()

    def describe(self) -> Dict[str, Any]:
        return {
            "state": self.state, "name": self.source.name, "step": self.step, "done": self.done,
            "total": self.total, "seconds_left": self.left, "id": folder_id(self.output_dir),
            "log": list(self.log)[-12:] if self.state == "failed" else [],
        }


_job: Optional[Job] = None
_job_lock = threading.Lock()


@atexit.register
def _stop_job() -> None:
    if _job is not None:
        _job.stop()


# --- the page ------------------------------------------------------------------------


@router.get("/")
def home_page():
    page = Path(__file__).parent / "templates" / "home.html"
    return HTMLResponse(page.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@router.get("/api/home")
def get_home():
    return {
        "folder": str(shoots_dir()),
        "shoots": [_describe(p) for p in _all_shoots()],
        "job": _job.describe() if _job else None,
    }


@router.get("/api/home/cover/{shoot_id}")
def cover(shoot_id: str):
    """A small picture to recognise a shoot by: the first photo of its set, else its first photo."""
    output_dir = next((p for p in _all_shoots() if folder_id(p) == shoot_id), None)
    if output_dir is not None:
        internal = output_dir / ".internal"
        previews = _read_json(internal / "preview_index.json")
        chosen = [n for g in _read_json(internal / "final_set.json").get("groups", []) for n in g.get("chosen", [])]
        for name in [*chosen, *previews][:20]:
            preview = internal / "previews" / Path(previews.get(name, "")).name
            for path in (thumbnail_path_for(preview), preview):
                if path.is_file():
                    return FileResponse(path, headers={"Cache-Control": "no-cache"})
    return _error("No picture for this shoot.", 404)


@router.get("/api/home/progress")
def progress():
    return _job.describe() if _job else {"state": "none"}


def _ask_for_folder() -> Optional[str]:
    """Shows the system's own folder window; None when closed without choosing."""
    title = "Choose the folder with your photos"
    if sys.platform == "darwin":
        command = ["osascript", "-e", "activate", "-e", f'POSIX path of (choose folder with prompt "{title}")']
    else:
        command = [sys.executable, "-c",
                   "import tkinter as t; from tkinter import filedialog as f; r = t.Tk(); r.withdraw(); "
                   f"r.attributes('-topmost', True); print(f.askdirectory(title={title!r}))"]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=600)
    if done.returncode and "-128" not in done.stderr:  # -128: the person pressed Cancel
        raise OSError(done.stderr.strip())
    return done.stdout.strip() or None


@router.post("/api/home/choose")
def choose_folder(body: Dict[str, Any]):
    try:
        return {"path": _ask_for_folder()}
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning(f"No folder window: {e}")
        return _error("The folder window could not be opened. Paste the folder's path instead.", 500)


@router.post("/api/home/check")
def check(body: Folder):
    """What is in a folder, before anything is analysed."""
    folder, wrong = _check_folder(body.path)
    if wrong:
        return _error(wrong)
    photos = count_photos(folder)
    if not photos:
        return _error("There are no photos this tool can read in that folder.")
    output_dir = _output_for(folder)
    known = _describe(output_dir) if is_shoot(output_dir) else None
    return {"path": str(folder), "name": folder.name, "photos": photos, "shoot": known}


@router.post("/api/home/analyse")
def analyse(body: Folder):
    global _job
    folder, wrong = _check_folder(body.path)
    if wrong:
        return _error(wrong)
    with _job_lock:
        if _job is not None and _job.state == "running":
            return _error(f"{_job.source.name} is still being analysed. Wait for it or stop it first.", 409)
        try:
            _job = Job(folder, _output_for(folder))
        except OSError as e:
            return _error(f"Could not start: {e}", 500)
    return _job.describe()


@router.post("/api/home/stop")
def stop(body: Dict[str, Any]):
    if _job is not None:
        _job.stop()
    return progress()


@router.post("/api/home/open")
def open_shoot(body: ShootRef):
    output_dir = next((p for p in _all_shoots() if folder_id(p) == body.id), None)
    if output_dir is None:
        return _error("That shoot is no longer there. Reload the page.", 404)
    _server().open_shoot(output_dir)
    return {"opened": body.id}
