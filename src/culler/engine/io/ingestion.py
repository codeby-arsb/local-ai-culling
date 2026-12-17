from collections import Counter
from datetime import datetime
import logging
import os
from pathlib import Path
from typing import List

import exifread

from culler.engine.models import ImageRecord, ExifData

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".arw", ".cr2", ".cr3", ".nef", ".dng"}


def parse_exif(file_path: Path) -> ExifData:
    exif_data = ExifData()
    try:
        with open(file_path, "rb") as f:
            # We process without details to speed it up and just get the top-level info
            tags = exifread.process_file(f, details=False)

            if "Image Model" in tags:
                exif_data.camera_model = str(tags["Image Model"])
            if "EXIF LensModel" in tags:
                exif_data.lens_model = str(tags["EXIF LensModel"])
            if "EXIF ISOSpeedRatings" in tags:
                try:
                    exif_data.iso = int(str(tags["EXIF ISOSpeedRatings"]))
                except ValueError:
                    pass
            if "EXIF FNumber" in tags:
                val = tags["EXIF FNumber"].values[0]
                if val.den != 0:
                    exif_data.aperture = float(val.num) / float(val.den)
            if "EXIF ExposureTime" in tags:
                exif_data.shutter_speed = str(tags["EXIF ExposureTime"])
            if "EXIF FocalLength" in tags:
                val = tags["EXIF FocalLength"].values[0]
                if val.den != 0:
                    exif_data.focal_length = float(val.num) / float(val.den)
            if "EXIF DateTimeOriginal" in tags:
                dt_str = str(tags["EXIF DateTimeOriginal"])
                try:
                    # EXIF format is typically "YYYY:MM:DD HH:MM:SS"
                    exif_data.capture_time = datetime.strptime(
                        dt_str, "%Y:%m:%d %H:%M:%S"
                    )
                except ValueError:
                    pass
    except Exception as e:
        logger.warning(f"Failed to read EXIF for {file_path.name}: {e}")

    return exif_data


def _skipped_bucket(filename: str) -> str:
    """Returns a privacy-safe category label for a skipped file's extension/type."""
    if filename.startswith("._"):
        return "._*"
    if filename == ".DS_Store" or (filename.startswith(".") and "." not in filename[1:]):
        return filename
    ext = Path(filename).suffix.lower()
    return ext if ext else "(no extension)"


def make_filenames_unique(records: List[ImageRecord], input_folder: Path) -> int:
    """
    Every later step (REVIEW/REJECT hardlinks, metadata, dashboard, feedback) identifies
    a photo by its filename. Two cameras or two card folders often produce the same
    names (DSC00001.JPG), and macOS treats names case-insensitively, so later
    duplicates are renamed '<subfolder>__<name>'. The first one (in sorted path order)
    keeps its name. Returns how many records were renamed.
    """
    original_names = {r.filename.casefold() for r in records}
    taken = set()
    renamed = 0
    for record in records:
        key = record.filename.casefold()
        if key not in taken:
            taken.add(key)
            continue

        try:
            rel_parent = Path(record.original_path).parent.relative_to(input_folder)
            prefix = "__".join(rel_parent.parts) or "root"
        except ValueError:
            prefix = Path(record.original_path).parent.name or "root"

        candidate = f"{prefix}__{record.filename}"
        n = 2
        while candidate.casefold() in taken or candidate.casefold() in original_names:
            candidate = f"{prefix}__{Path(record.filename).stem}__{n}{Path(record.filename).suffix}"
            n += 1

        taken.add(candidate.casefold())
        record.filename = candidate
        renamed += 1

    if renamed:
        logger.warning(
            f"{renamed} photos share a filename with another photo in a different folder; "
            "they are shown and exported as '<subfolder>__<name>' so nothing is overwritten."
        )
    return renamed


def ingest_folder(input_folder: Path) -> List[ImageRecord]:
    """Scans the input folder, reads basic EXIF, and initializes ImageRecords."""
    records = []
    skipped_counts: Counter[str] = Counter()

    if not input_folder.exists() or not input_folder.is_dir():
        logger.error(f"Input folder not found: {input_folder}")
        return records

    logger.info(f"Scanning {input_folder} for supported images...")

    for root, dirs, files in os.walk(input_folder):
        dirs.sort()  # deterministic order, so renamed duplicates get the same names every run
        for file in sorted(files):
            if file.startswith("."):
                skipped_counts[_skipped_bucket(file)] += 1
                continue

            file_path = Path(root) / file
            ext = file_path.suffix.lower()

            if ext in SUPPORTED_EXTENSIONS:
                # Read EXIF directly from the file to avoid decoding the image payload
                exif = parse_exif(file_path)

                # Create ImageRecord
                record = ImageRecord(
                    original_path=str(file_path),
                    filename=file_path.name,
                    file_extension=ext,
                    exif=exif,
                )
                records.append(record)
            else:
                skipped_counts[_skipped_bucket(file)] += 1

    make_filenames_unique(records, input_folder)

    skipped_total = sum(skipped_counts.values())
    logger.info(f"Ingested {len(records)} images.")
    if skipped_total > 0:
        details = ", ".join(f"{k} x{v}" for k, v in sorted(skipped_counts.items()))
        logger.info(f"Skipped {skipped_total} non-image files: {details}")
    else:
        logger.info("Skipped 0 non-image files.")
    return records
