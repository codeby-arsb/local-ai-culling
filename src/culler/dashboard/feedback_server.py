import csv
import glob
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Iterable, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel
import uvicorn

from culler.ai.aesthetic import MODEL_ID as VECTORS_MODEL, load_vectors
from culler.cull.final_set import CHOICES_FILENAME, SET_FILENAME
from culler.cull.moments import TIMING_FILENAME
from culler.dashboard.cull_api import router as cull_router
from culler.dashboard.home import folder_id, router as home_router, shoot_name
from culler.engine.io.preview import PREVIEW_INDEX_NAME, thumbnail_path_for
from culler.ranking.__main__ import load_pipeline_features
from culler.engine.config import AppConfig
from culler.ranking.content import content_scores
from culler.ranking.personalize import AESTHETIC_FEATURE, has_enough_background, rank_photos
from culler.taste.library import SOURCE_DASHBOARD, SOURCE_IMPORT, UNDONE, TasteLibrary

logger = logging.getLogger(__name__)

app = FastAPI(title="Local AI Culling Feedback Server")
# Only answer requests addressed to this computer, so a website cannot reach the
# dashboard by pointing its own domain name at 127.0.0.1.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
app.include_router(cull_router)
app.include_router(home_router)


@app.middleware("http")
async def refuse_strays(request: Request, call_next):
    """
    Refuses changes sent by another website, and changes from a page that still shows a
    different shoot than the open one (two tabs), so a choice never lands in the wrong shoot.
    """
    if request.method not in ("GET", "HEAD"):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return JSONResponse({"message": "Requests from other websites are refused."}, status_code=403)
    path = request.url.path
    if _OUTPUT_DIR is None and path.startswith(("/api/cull/", "/api/images/")):
        return JSONResponse({"message": "No shoot is open. Choose one on the home page."}, status_code=404)
    shown = request.headers.get("x-shoot") or request.query_params.get("s")
    if shown and _OUTPUT_DIR is not None and shown != folder_id(Path(_OUTPUT_DIR)):
        return JSONResponse(
            {"message": "Another shoot was opened in a different tab, so this was not saved. "
                        "Open this shoot again from the home page."}, status_code=409)
    response = await call_next(request)
    if not shown and path.startswith(("/api/cull/full/", "/api/images/")):
        # Cameras reuse file names, so without the shoot in the address a remembered
        # picture could belong to the shoot that was open before.
        response.headers["Cache-Control"] = "no-cache"
    return response

# We will mount static directories later inside the run_server function
# to ensure we use the correct dynamic output_dir path.


class FeedbackRecord(BaseModel):
    filename: str
    ai_classification: str
    photographer_decision: str
    override_direction: str = None
    reason_category: str = None
    additional_notes: str = None
    classification_score: float = 0.0
    review_time_ms: float = 0.0


_OUTPUT_DIR = None
# Culling-page files that belong to one shoot and are set aside when the folder gets a new one.
SHOOT_FILES = (TIMING_FILENAME, SET_FILENAME, CHOICES_FILENAME)
_SHOOT_ID = None  # this output folder's dataset_id in the taste library, once registered
_SAME_PHOTOS = set()  # shoots in the library with photos of this one: never used to pick from it


def _taste_library():
    """The taste library, or None when it is switched off (taste.enabled: false)."""
    if not AppConfig.get("taste.enabled", True):
        return None
    return TasteLibrary()


def sync_taste_library(output_dir: Path) -> None:
    """
    Registers this shoot in the taste library and copies in the decisions already
    made in its dashboard, so they count for later shoots. A shoot imported from a keeps
    folder is left as imported: newer dashboard decisions were saved when they were made.
    Never stops the dashboard.
    """
    global _SHOOT_ID, _SAME_PHOTOS
    _SHOOT_ID, _SAME_PHOTOS = None, set()
    library = _taste_library()
    if library is None:
        return
    try:
        session = json.loads((output_dir / "session.json").read_text(encoding="utf-8"))
        features_df = load_pipeline_features(output_dir)
        vectors = photo_vectors_by_name(output_dir)
        shoot_id = library.adopt(session["dataset_id"], features_df, vectors)
        _SAME_PHOTOS = {shoot_id, *library.same_photos(features_df, vectors)}
        library.add_shoot(
            shoot_id, shoot_name(output_dir), features_df,
            source=SOURCE_DASHBOARD,
        )
        imported = any(s.shoot_id == shoot_id and s.source == SOURCE_IMPORT for s in library.shoots())
        decisions = {} if imported else _latest_feedback_decisions(output_dir)
        if decisions:
            library.record_decisions(shoot_id, decisions)
        if vectors:
            library.add_vectors(shoot_id, VECTORS_MODEL, vectors)
        _SHOOT_ID = shoot_id
        logger.info(f"Taste library: {library.path} ({len(library.shoots())} shoots)")
    except Exception as e:
        logger.warning(f"Taste library not updated for this shoot: {e}")


def learn_from_group(frames: Sequence[str], suggested: Sequence[str], chosen: Sequence[str], reviewed: bool) -> None:
    """
    Teaches the taste library what one checked group of look-alikes says: the photos used
    are keeps; the tool's own picks that were swapped out, and groups where nothing was
    used although one was picked, are not. A look-alike passed over for a better one says little, so it is left out.
    Photos culled by hand and shoots taught from a keeps folder already say more.
    """
    library = _taste_library()
    if library is None or not _SHOOT_ID:
        return
    try:
        if any(s.shoot_id == _SHOOT_ID and s.source == SOURCE_IMPORT for s in library.shoots()):
            return
        by_hand = _latest_feedback_decisions(Path(_OUTPUT_DIR))
        learned = {}
        for fn in frames:
            if fn in by_hand:
                continue
            learned[fn] = UNDONE
            if reviewed and fn in chosen:
                learned[fn] = "KEEP"
            elif reviewed and suggested and (fn in suggested or not chosen):
                learned[fn] = "REJECT"
        library.record_decisions(_SHOOT_ID, learned)
    except Exception as e:
        logger.warning(f"Could not save the choice to the taste library: {e}")


def photo_vectors_by_name(output_dir: Path) -> Dict[str, np.ndarray]:
    """{filename: the aesthetic model's description}, for photos that have one."""
    saved = load_vectors(output_dir / ".internal")
    if not saved:
        return {}
    index = _load_preview_index(output_dir)
    return {fn: saved[Path(p).name] for fn, p in index.items() if Path(p).name in saved}


def _standard(scores: Dict[str, float]) -> Dict[str, float]:
    values = np.array(list(scores.values()), dtype=float)
    mean, spread = np.nanmean(values), np.nanstd(values) or 1.0
    return {k: (v - mean) / spread for k, v in scores.items()}


def scores_from_earlier_shoots(output_dir: Path) -> Dict[str, float]:
    """
    {filename: how much it resembles keepers from earlier shoots}: face numbers plus,
    when both this shoot and the library have them, what the photos show. Falls back
    to the aesthetic score, and to nothing when there is neither.
    """
    try:
        features_df = load_pipeline_features(output_dir)
        library = _taste_library()
        background = library.training_rows(exclude_shoot=_SAME_PHOTOS) if library else None
        if not has_enough_background(background):
            return dict(zip(features_df["filename"].astype(str), features_df[AESTHETIC_FEATURE].astype(float)))
        ranked, _ = rank_photos(features_df, picks=[], background=background)
        scores = _standard(dict(zip(ranked["filename"], ranked["score"].astype(float))))
        vectors = photo_vectors_by_name(output_dir)
        if vectors:
            names = list(vectors)
            train = library.training_vectors(VECTORS_MODEL, exclude_shoot=_SAME_PHOTOS)
            content = content_scores(names, np.stack([vectors[n] for n in names]), *train)
            if content:
                content = _standard(content)
                scores = {fn: s + content.get(fn, 0.0) for fn, s in scores.items()}
        return scores
    except Exception as e:
        logger.warning(f"No scores for the suggestion: {e}")
        return {}


def get_severity(ai: str, human: str) -> str:
    if ai == human:
        return "None"
    if human == "SKIPPED":
        return "None"
    if (ai == "KEEP" and human == "REJECT") or (ai == "REJECT" and human == "KEEP"):
        return "Major"
    return "Minor"


@app.get("/api/images")
def get_images():
    global _OUTPUT_DIR
    if not _OUTPUT_DIR:
        return JSONResponse({"error": "Output dir not set"}, status_code=500)

    export_csv = Path(_OUTPUT_DIR) / "final_export.csv"
    feedback_csv = Path(_OUTPUT_DIR) / ".internal" / "photographer_feedback.csv"

    if not export_csv.exists():
        return JSONResponse({"error": "final_export.csv not found"}, status_code=404)

    df = pd.read_csv(export_csv)

    # Map final_export.csv columns to internal frontend keys
    column_mapping = {
        "Filename": "filename",
        "Decision": "classification",
        "Duplicate Group": "duplicate_group_id",
        "Burst Size": "burst_size",
    }
    df = df.rename(columns=lambda c: column_mapping.get(c, c))

    # Filter out already reviewed
    reviewed_set = set()
    if feedback_csv.exists():
        reviewed_set = set(_latest_feedback_decisions(Path(_OUTPUT_DIR)))

    total_images = len(df)
    total_reviewed = len(reviewed_set)

    # Filter remaining
    df_remaining = df[~df["filename"].isin(reviewed_set)]

    # Convert to list of dicts safely handling NaNs
    images = json.loads(df_remaining.to_json(orient="records"))

    return {
        "images": images,
        "total": total_images,
        "completed": total_reviewed,
        "remaining": len(images),
    }


@app.post("/api/feedback")
def post_feedback(feedback: FeedbackRecord):
    global _OUTPUT_DIR
    feedback_csv = Path(_OUTPUT_DIR) / ".internal" / "photographer_feedback.csv"
    feedback_csv.parent.mkdir(parents=True, exist_ok=True)

    severity = get_severity(feedback.ai_classification, feedback.photographer_decision)

    record = {
        "filename": feedback.filename,
        "ai_classification": feedback.ai_classification,
        "photographer_decision": feedback.photographer_decision,
        "override_direction": feedback.override_direction or "",
        "reason_category": feedback.reason_category or "",
        "additional_notes": feedback.additional_notes or "",
        "classification_score": feedback.classification_score,
        "review_time_ms": feedback.review_time_ms,
        "disagreement_severity": severity,
        "timestamp": datetime.now().isoformat(),
    }

    _append_feedback_row(feedback_csv, record)
    library = _taste_library()
    if library is not None and _SHOOT_ID:
        try:
            library.record_decisions(_SHOOT_ID, {feedback.filename: feedback.photographer_decision})
        except Exception as e:
            logger.warning(f"Could not save the decision to the taste library: {e}")

    update_summary()
    return {"status": "success"}


def save_decisions(rows: Iterable[Tuple[str, str, str]], review_time_ms: float = 0.0) -> None:
    """Saves (filename, AI classification, decision) rows here and in the taste library."""
    feedback_csv = Path(_OUTPUT_DIR) / ".internal" / "photographer_feedback.csv"
    feedback_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    for filename, ai, decision in rows:
        _append_feedback_row(feedback_csv, {
            "filename": filename,
            "ai_classification": ai,
            "photographer_decision": decision,
            "override_direction": "",
            "reason_category": "",
            "additional_notes": "",
            "classification_score": 0.0,
            "review_time_ms": round(review_time_ms, 1),
            "disagreement_severity": "None" if decision == UNDONE else get_severity(ai, decision),
            "timestamp": datetime.now().isoformat(),
        })
    library = _taste_library()
    if library is not None and _SHOOT_ID:
        try:
            library.record_decisions(_SHOOT_ID, {fn: dec for fn, _, dec in rows})
        except Exception as e:
            logger.warning(f"Could not save the decisions to the taste library: {e}")
    update_summary()


def _append_feedback_row(feedback_csv: Path, record: Dict[str, object]) -> None:
    """
    Appends one decision. Only a file written by an older version with different
    columns is rewritten (once), so saving stays fast however long the session gets.
    """
    fields = list(record.keys())
    if feedback_csv.exists() and feedback_csv.stat().st_size > 0:
        with open(feedback_csv, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != fields:
            df_existing = pd.read_csv(feedback_csv)
            if "override_direction" not in df_existing.columns:
                df_existing["override_direction"] = "Legacy"
            if "review_time_ms" not in df_existing.columns:
                df_existing["review_time_ms"] = 0.0
            df_combined = pd.concat([df_existing, pd.DataFrame([record])], ignore_index=True)
            df_combined.to_csv(feedback_csv, index=False)
            return
        with open(feedback_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(record)
        return
    with open(feedback_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(record)


def update_summary():
    global _OUTPUT_DIR
    feedback_csv = Path(_OUTPUT_DIR) / ".internal" / "photographer_feedback.csv"
    summary_csv = Path(_OUTPUT_DIR) / ".internal" / "feedback_summary.csv"

    if not feedback_csv.exists():
        return

    df = pd.read_csv(feedback_csv)
    if "filename" in df.columns:
        df = df.drop_duplicates(subset=["filename"], keep="last")
    df = df[df["photographer_decision"] != UNDONE]

    total_reviewed = len(df)
    total_skipped = len(df[df["photographer_decision"] == "SKIPPED"])

    df_judged = df[df["photographer_decision"] != "SKIPPED"]

    major_disagreements = len(df_judged[df_judged["disagreement_severity"] == "Major"])
    minor_disagreements = len(df_judged[df_judged["disagreement_severity"] == "Minor"])
    agreements = len(df_judged[df_judged["disagreement_severity"] == "None"])

    agreement_rate = (agreements / len(df_judged) * 100) if len(df_judged) > 0 else 0.0

    # Calculate estimated time saved
    avg_review_time = (
        df_judged["review_time_ms"].mean()
        if "review_time_ms" in df_judged.columns
        else 0.0
    )
    agreed_rejects = len(
        df_judged[
            (df_judged["ai_classification"] == "REJECT")
            & (df_judged["photographer_decision"] == "REJECT")
        ]
    )
    time_saved_ms = agreed_rejects * avg_review_time
    time_saved_sec = time_saved_ms / 1000.0

    reason_counts = df_judged["reason_category"].value_counts().to_dict()

    # Save a simple flat summary
    summary_data = {
        "Total Reviewed": total_reviewed,
        "Total Skipped": total_skipped,
        "Agreement Rate (%)": round(agreement_rate, 2),
        "Major Disagreements": major_disagreements,
        "Minor Disagreements": minor_disagreements,
        "Estimated Time Saved (s)": round(time_saved_sec, 1),
    }

    for reason, count in reason_counts.items():
        if pd.isna(reason) or not str(reason).strip():
            continue
        summary_data[f"Reason: {reason}"] = count

    summary_df = pd.DataFrame([summary_data])
    summary_df.to_csv(summary_csv, index=False)


@app.get("/api/stats")
def get_stats():
    global _OUTPUT_DIR
    if not _OUTPUT_DIR:
        return JSONResponse({"error": "Output dir not set"}, status_code=500)

    summary_csv = Path(_OUTPUT_DIR) / ".internal" / "feedback_summary.csv"
    if not summary_csv.exists():
        return {"stats": {}}

    df = pd.read_csv(summary_csv)
    return {"stats": df.to_dict(orient="records")[0]}


def _latest_feedback_decisions(output_dir: Path) -> Dict[str, str]:
    """Returns mapping of filename -> latest photographer_decision from feedback CSV."""
    feedback_csv = output_dir / ".internal" / "photographer_feedback.csv"
    if not feedback_csv.exists():
        return {}
    df = pd.read_csv(feedback_csv)
    if df.empty or "filename" not in df.columns or "photographer_decision" not in df.columns:
        return {}
    latest = df.drop_duplicates(subset=["filename"], keep="last")
    return {
        str(fn): str(dec).strip()
        for fn, dec in zip(latest["filename"], latest["photographer_decision"])
        if pd.notna(fn) and pd.notna(dec) and str(dec).strip() != UNDONE
    }


@app.post("/api/rank")
def post_rank():
    """
    Ranks remaining undecided REVIEW photos by similarity to KEEP picks using
    the frozen culler.ranking model. Read-only: writes nothing to disk.
    """
    global _OUTPUT_DIR
    if not _OUTPUT_DIR:
        return JSONResponse({"error": "Output dir not set"}, status_code=500)

    output_dir = Path(_OUTPUT_DIR)
    decisions = _latest_feedback_decisions(output_dir)
    picks = [fn for fn, dec in decisions.items() if dec == "KEEP"]

    background = None
    library = _taste_library()
    if library is not None:
        try:
            background = library.training_rows(exclude_shoot=_SAME_PHOTOS)
        except Exception as e:
            logger.warning(f"Could not read the taste library: {e}")
    use_background = has_enough_background(background)
    if not use_background:
        background = None

    not_enough = (
        "Mark at least 8 photos as KEEP first; you have {n}. Or teach it from shoots "
        "you've already culled: python -m culler.taste import --output <output> --keeps <keeps folder>"
    )
    if len(picks) < 8 and not use_background:
        msg = not_enough.format(n=len(picks))
        return JSONResponse({"message": msg, "detail": msg}, status_code=400)

    try:
        features_df = load_pipeline_features(output_dir)
    except FileNotFoundError as e:
        return JSONResponse({"message": str(e), "detail": str(e)}, status_code=404)

    valid_filenames = set(features_df["filename"].astype(str))
    valid_picks = [p for p in picks if p in valid_filenames]
    # Earlier shoots only stand in until this shoot has 8 picks. Tested on five shoots,
    # they ranked about as well as 8-16 picks, but adding them to 8+ picks did not
    # help on average, so from 8 picks on the ranking uses this shoot's picks alone.
    if len(valid_picks) >= 8:
        use_background, background = False, None
    if len(valid_picks) < 8 and not use_background:
        msg = not_enough.format(n=len(valid_picks))
        return JSONResponse({"message": msg, "detail": msg}, status_code=400)

    try:
        ranked_df, top_weights = rank_photos(
            features_df,
            picks=valid_picks,
            burst_ids=features_df.get("duplicate_group_id"),
            min_picks=8,
            background=background,
        )
    except ValueError as e:
        msg = str(e)
        return JSONResponse({"message": msg, "detail": msg}, status_code=400)

    cls_map = dict(
        zip(
            features_df["filename"].astype(str),
            features_df["classification"].astype(str),
        )
    )
    decided_set = set(decisions.keys())
    undecided_review = ranked_df[
        (~ranked_df["filename"].astype(str).isin(decided_set))
        & (ranked_df["filename"].astype(str).map(cls_map) == "REVIEW")
    ]

    ranked_items = [
        {
            "filename": str(row["filename"]),
            "rank": idx,
            "in_pick_burst": bool(row["in_pick_burst"]),
        }
        for idx, (_, row) in enumerate(undecided_review.iterrows(), start=1)
    ]

    return {
        "pick_count": len(valid_picks),
        "library_shoots": int(background["shoot_id"].nunique()) if use_background else 0,
        "library_keeps": int(background["is_keep"].sum()) if use_background else 0,
        "top_weights": top_weights[:3],
        "ranked": ranked_items,
    }


@app.get("/api/inspector/{filename}")
def get_inspector_metadata(filename: str):
    global _OUTPUT_DIR
    if not _OUTPUT_DIR:
        return JSONResponse({"error": "Output dir not set"}, status_code=500)

    metadata_json = Path(_OUTPUT_DIR) / ".internal" / "metadata" / f"{filename}.json"
    if not metadata_json.exists():
        return JSONResponse(
            {"error": "Metadata not found for this image"}, status_code=404
        )

    try:
        with open(metadata_json, "r") as f:
            return JSONResponse(json.load(f))
    except Exception as e:
        logger.error(f"Failed to read metadata for {filename}: {e}")
        return JSONResponse({"error": "Failed to read metadata"}, status_code=500)




_preview_index_cache: Dict[str, Tuple[int, Dict[str, str]]] = {}


def _load_preview_index(output_dir: Path) -> Dict[str, str]:
    """Reads .internal/preview_index.json once and again only when the file changes."""
    index_path = output_dir / ".internal" / PREVIEW_INDEX_NAME
    try:
        mtime_ns = index_path.stat().st_mtime_ns
    except OSError:
        return {}
    cached = _preview_index_cache.get(str(index_path))
    if cached and cached[0] == mtime_ns:
        return cached[1]
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        data = data if isinstance(data, dict) else {}
    except Exception as e:
        logger.error(f"Failed to read preview index: {e}")
        return {}
    _preview_index_cache[str(index_path)] = (mtime_ns, data)
    return data


def _find_preview_file(output_dir: Path, filename: str):
    """
    Exact lookup through .internal/preview_index.json (written by each run).
    Output folders from older versions have no index; for those, fall back to the
    old '<stem>_<hash>.jpg' naming, matching only that exact pattern.
    """
    preview_dir = output_dir / ".internal" / "previews"
    if not preview_dir.exists():
        return None

    preview_name = _load_preview_index(output_dir).get(filename)
    if preview_name:
        candidate = preview_dir / Path(preview_name).name
        if candidate.exists():
            return candidate
        return None

    stem = Path(filename).stem
    legacy = sorted(
        (
            p
            for p in preview_dir.glob(f"{glob.escape(stem)}_*.jpg")
            if p.stem[len(stem) + 1:].lstrip("-").isdigit()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if legacy:
        return legacy[0]
    return None


@app.get("/api/images/{filename}")
def serve_image(filename: str, mode: str = Query("original")):
    """
    Serve the image directly.
    mode='thumb': small grid thumbnail (falls back to the preview for older output folders).
    mode='preview': tries to serve a lightweight preview from .internal/previews.
    mode='original': serves original image for standard web formats, or falls back to rendered preview for RAW files.
    """
    raw_extensions = {".arw", ".cr2", ".cr3", ".nef", ".dng"}
    is_raw = Path(filename).suffix.lower() in raw_extensions

    if mode in ("thumb", "preview") or is_raw:
        preview_file = _find_preview_file(Path(_OUTPUT_DIR), filename)
        if preview_file is not None:
            if mode == "thumb":
                thumb = thumbnail_path_for(preview_file)
                if thumb.exists():
                    return FileResponse(thumb)
            return FileResponse(preview_file)

    # 2. For original-mode non-RAW requests, serve hardlinked original exports first
    if mode == "original" and not is_raw:
        for folder in ["KEEP", "REVIEW", "REJECT"]:
            path = Path(_OUTPUT_DIR) / folder / filename
            if path.exists():
                return FileResponse(path)

    # 3. Try visual export folders (if --profile was used)
    for folder in ["keep_preview", "review_preview", "reject_preview"]:
        path = Path(_OUTPUT_DIR) / folder / filename
        if path.exists():
            return FileResponse(path)

    # 4. Fallback to hardlinked final export folders
    for folder in ["KEEP", "REVIEW", "REJECT"]:
        path = Path(_OUTPUT_DIR) / folder / filename
        if path.exists():
            return FileResponse(path)

    # 5. No folders (photos on another drive or on exFAT): the original itself,
    # but only a file listed in this run's final_export.csv.
    if not is_raw:
        source = _source_paths(Path(_OUTPUT_DIR)).get(filename)
        if source and Path(source).is_file():
            return FileResponse(source)

    return JSONResponse({"error": "Image not found"}, status_code=404)


_source_path_cache: Dict[str, Tuple[int, Dict[str, str]]] = {}


def _source_paths(output_dir: Path) -> Dict[str, str]:
    """{filename: original path} from final_export.csv, re-read only when it changes."""
    export_csv = output_dir / "final_export.csv"
    try:
        mtime_ns = export_csv.stat().st_mtime_ns
    except OSError:
        return {}
    cached = _source_path_cache.get(str(export_csv))
    if cached and cached[0] == mtime_ns:
        return cached[1]
    mapping: Dict[str, str] = {}
    try:
        with open(export_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("Filename") and row.get("Source Path"):
                    mapping[row["Filename"]] = row["Source Path"]
    except Exception as e:
        logger.error(f"Failed to read final_export.csv: {e}")
        return {}
    _source_path_cache[str(export_csv)] = (mtime_ns, mapping)
    return mapping


@app.get("/grid")
def serve_index():
    # Serve index.html directly
    html_path = Path(__file__).parent / "templates" / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Templates not found</h1>", status_code=404)


def manage_session(output_dir: Path):
    session_file = output_dir / "session.json"
    feedback_session_file = output_dir / ".internal" / "feedback_session.json"

    if not session_file.exists():
        logger.warning("No session.json found. Cannot perform session management.")
        return

    try:
        with open(session_file, "r", encoding="utf-8") as f:
            current_session = json.load(f)
    except Exception as e:
        logger.error(f"Failed to read session.json: {e}")
        return

    internal_dir = output_dir / ".internal"
    internal_dir.mkdir(parents=True, exist_ok=True)
    feedback_csv = internal_dir / "photographer_feedback.csv"
    summary_csv = internal_dir / "feedback_summary.csv"

    needs_archive = False
    old_id = "legacy"
    dataset_name = "unknown"

    if feedback_session_file.exists():
        try:
            with open(feedback_session_file, "r", encoding="utf-8") as f:
                old_session = json.load(f)

            if old_session.get("dataset_id") != current_session.get("dataset_id"):
                needs_archive = True
                old_id = old_session.get("dataset_id", "unknown")
                dataset_name = old_session.get("dataset_name", "unknown")
        except Exception as e:
            logger.error(f"Failed to read feedback_session.json: {e}")
            needs_archive = True
    elif feedback_csv.exists():
        # Transitioning from legacy system
        needs_archive = True

    if needs_archive:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.info(
            f"New dataset detected. Archiving old session: {dataset_name} ({old_id})"
        )

        try:
            if feedback_csv.exists():
                archive_name = f"photographer_feedback_{dataset_name}_{timestamp}.csv"
                feedback_csv.rename(internal_dir / archive_name)
                logger.info(f"Archived feedback to {archive_name}")

            if summary_csv.exists():
                archive_name = f"feedback_summary_{dataset_name}_{timestamp}.csv"
                summary_csv.rename(internal_dir / archive_name)
                logger.info(f"Archived summary to {archive_name}")

            for name in SHOOT_FILES:
                path = internal_dir / name
                if path.exists():
                    path.rename(path.with_stem(f"{path.stem}_{dataset_name}_{timestamp}"))
        except Exception as e:
            logger.error(f"Failed during session archiving: {e}")

    # Save current session as the active feedback session
    try:
        with open(feedback_session_file, "w", encoding="utf-8") as f:
            json.dump(current_session, f, indent=4)
    except Exception as e:
        logger.error(f"Failed to write feedback_session.json: {e}")


def open_shoot(output_dir: Path) -> None:
    """Makes this the shoot every page works on."""
    global _OUTPUT_DIR
    _OUTPUT_DIR = output_dir
    # Archive old data if the folder's dataset changed
    manage_session(output_dir)
    sync_taste_library(output_dir)


def run_server(output_dir: Optional[Path] = None, port: int = 8000):
    """Starts with this shoot open, or with only the home page when there is none."""
    if output_dir is not None:
        open_shoot(output_dir)
        _mount_exports(output_dir)
    logger.info(f"Home page: http://localhost:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


def _mount_exports(output_dir: Path) -> None:
    # Mount previews statically from visual export folders
    for folder in ["keep_preview", "review_preview", "reject_preview"]:
        folder_path = output_dir / folder
        if folder_path.exists():
            app.mount(
                f"/{folder}", StaticFiles(directory=str(folder_path)), name=folder
            )
        else:
            logger.debug(f"Preview directory {folder_path} not found.")
