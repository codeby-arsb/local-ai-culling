import hashlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
import rawpy

from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)

# Max dimensions for preview images to save RAM in subsequent processing
PREVIEW_MAX_SIZE = (1920, 1080)

RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".dng"}

# Small copies for the dashboard's grid view, so scrolling a big shoot stays fast.
THUMB_MAX_SIZE = (480, 480)

# Bump when the way previews are rendered changes, so old cached files are not reused.
PREVIEW_FORMAT_VERSION = 1

# Maps each photo's filename to its preview file inside .internal/previews.
PREVIEW_INDEX_NAME = "preview_index.json"


def preview_cache_key(original_path: Path) -> str:
    """
    Stable cache key for an original file: same path, size and modification time
    give the same key in every run (unlike Python's per-process salted hash()).
    """
    try:
        st = original_path.stat()
        size, mtime_ns = st.st_size, st.st_mtime_ns
    except OSError:
        size, mtime_ns = -1, -1
    raw_key = f"{original_path.resolve()}|{size}|{mtime_ns}|v{PREVIEW_FORMAT_VERSION}"
    return hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:16]


def preview_filename_for(record: ImageRecord) -> str:
    return f"{record.filename}.{preview_cache_key(Path(record.original_path))}.jpg"


def thumbnail_path_for(preview_path: Path) -> Path:
    """'<name>.<key>.jpg' -> '<name>.<key>.thumb.jpg' next to it."""
    return preview_path.with_name(preview_path.stem + ".thumb.jpg")


def _ensure_thumbnail(preview_path: Path) -> None:
    thumb_path = thumbnail_path_for(preview_path)
    if thumb_path.exists():
        return
    try:
        with Image.open(preview_path) as img:
            img.thumbnail(THUMB_MAX_SIZE)
            tmp_path = thumb_path.with_name(thumb_path.name + ".tmp")
            img.convert("RGB").save(tmp_path, "JPEG", quality=80)
        os.replace(tmp_path, thumb_path)
    except Exception as e:
        logger.warning(f"Could not make grid thumbnail for {preview_path.name}: {e}")


def open_raw_embedded_image(original_path: Path) -> Optional[Image.Image]:
    """
    Returns the RAW file's embedded preview at its native size (RGB, EXIF orientation
    applied), or None when the file has no usable embedded preview.
    """
    with rawpy.imread(str(original_path)) as raw:
        try:
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            return None
        if thumb.format == rawpy.ThumbFormat.JPEG:
            image = Image.open(io.BytesIO(thumb.data))
            image = ImageOps.exif_transpose(image)
        elif thumb.format == rawpy.ThumbFormat.BITMAP:
            image = Image.fromarray(thumb.data)
        else:
            return None
        return image.convert("RGB")


def _to_bgr(image: Image.Image) -> np.ndarray:
    """RGB PIL image -> BGR array, as cv2.imread would return it (identical pixels for JPEGs)."""
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _decode_raw_half_size(original_path: Path) -> Image.Image:
    with rawpy.imread(str(original_path)) as raw:
        rgb = raw.postprocess(half_size=True, use_camera_wb=True)
    return Image.fromarray(rgb)


def _save_preview_atomically(image: Image.Image, preview_path: Path) -> None:
    """Writes to a temp file first so an interrupted run never leaves a half-written preview to reuse."""
    tmp_path = preview_path.with_name(preview_path.name + ".tmp")
    image.save(tmp_path, "JPEG", quality=85)
    os.replace(tmp_path, preview_path)


def generate_preview(record: ImageRecord, cache_dir: Path) -> ImageRecord:
    """
    Extracts embedded preview from RAW, or resizes JPEG/PNG,
    and saves it to the cache directory. Updates record.preview_path.
    """
    original_path = Path(record.original_path)
    preview_path = cache_dir / preview_filename_for(record)

    if preview_path.exists():
        record.preview_path = str(preview_path)
        _ensure_thumbnail(preview_path)
        return record

    ext = record.file_extension.lower()

    try:
        if ext in RAW_EXTENSIONS:
            try:
                try:
                    image = open_raw_embedded_image(original_path)
                except Exception:
                    if not record.jpeg_path:
                        raise
                    image = None
                if image is None and record.jpeg_path:
                    with Image.open(record.jpeg_path) as img:
                        image = ImageOps.exif_transpose(img).convert("RGB")
                if image is None:
                    logger.warning(
                        f"No usable embedded preview in {record.filename}, performing basic decoding (slow)."
                    )
                    image = _decode_raw_half_size(original_path)
                else:
                    record.image_original_bgr = _to_bgr(image)
                image.thumbnail(PREVIEW_MAX_SIZE)
                _save_preview_atomically(image, preview_path)
            except Exception as e:
                logger.error(f"Failed to process RAW {record.filename}: {e}")

        elif ext in {".jpg", ".jpeg", ".png"}:
            # Regular image, just resize to create a smaller proxy
            with Image.open(original_path) as img:
                img = ImageOps.exif_transpose(img)
                # Convert to RGB to avoid alpha channel issues in JPEG
                if img.mode != "RGB":
                    img = img.convert("RGB")
                record.image_original_bgr = _to_bgr(img)
                img.thumbnail(PREVIEW_MAX_SIZE)
                _save_preview_atomically(img, preview_path)

        if preview_path.exists():
            record.preview_path = str(preview_path)
            _ensure_thumbnail(preview_path)
        else:
            logger.error(f"Failed to generate preview for {record.filename}")

    except Exception as e:
        logger.error(f"Exception during preview generation for {record.filename}: {e}")

    return record


def write_preview_index(records: Iterable[ImageRecord], internal_dir: Path) -> Path:
    """Writes {filename: preview file name} so the dashboard serves exactly this run's previews."""
    index: Dict[str, str] = {
        r.filename: Path(r.preview_path).name
        for r in records
        if r.filename and r.preview_path
    }
    internal_dir.mkdir(parents=True, exist_ok=True)
    index_path = internal_dir / PREVIEW_INDEX_NAME
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index_path


def preview_generation_module(cache_dir: Path):
    """
    Returns a callable module that takes an ImageRecord and returns an ImageRecord.
    """

    def _module(record: ImageRecord) -> ImageRecord:
        return generate_preview(record, cache_dir)

    _module.__name__ = "PreviewGeneration"
    return _module
