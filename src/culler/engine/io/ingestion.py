from collections import Counter
from datetime import datetime
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, List

import exifread

from culler.engine.io.preview import RAW_EXTENSIONS
from culler.engine.models import ImageRecord, ExifData, twin_name

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".arw", ".cr2", ".cr3", ".nef", ".dng"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
# A RAW and JPEG of one shot carry the same capture time; further apart, only the name is the same.
PAIR_MAX_SECONDS = 2


def pair_names(filenames: Iterable[str]) -> Dict[str, str]:
    """
    {RAW: its JPEG} among the files of one folder: the same name apart from the extension.
    Names shared by more than one RAW or more than one JPEG are left out as unclear.
    """
    by_stem: Dict[str, List[str]] = {}
    for name in filenames:
        by_stem.setdefault(Path(name).stem.casefold(), []).append(name)
    pairs = {}
    for names in by_stem.values():
        raws = [n for n in names if Path(n).suffix.lower() in RAW_EXTENSIONS]
        jpegs = [n for n in names if Path(n).suffix.lower() in JPEG_EXTENSIONS]
        if len(raws) == len(jpegs) == 1:
            pairs[raws[0]] = jpegs[0]
    return pairs


def join_pairs(records: List[ImageRecord]) -> List[ImageRecord]:
    """One folder's records with each RAW+JPEG pair as one photo: the RAW, which knows its JPEG."""
    by_name = {r.filename: r for r in records}
    joined = set()
    for raw_name, jpeg_name in pair_names(by_name).items():
        raw, jpeg = by_name[raw_name], by_name[jpeg_name]
        times = raw.exif.capture_time, jpeg.exif.capture_time
        if all(times) and abs((times[0] - times[1]).total_seconds()) > PAIR_MAX_SECONDS:
            continue
        if times[0] is None:  # not every RAW format's EXIF can be read
            raw.exif = jpeg.exif
        raw.jpeg_path = jpeg.original_path
        joined.add(jpeg_name)
    return [r for r in records if r.filename not in joined]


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
    keeps its name. The JPEG of a RAW+JPEG pair is exported under its RAW's name, so that
    name is reserved too. Returns how many records were renamed.
    """

    def names_of(record: ImageRecord, filename: str) -> set:
        names = [filename] + ([twin_name(filename, record.jpeg_path)] if record.jpeg_path else [])
        return {n.casefold() for n in names}

    original_names = set().union(*(names_of(r, r.filename) for r in records))
    taken = set()
    renamed = 0
    for record in records:
        names = names_of(record, record.filename)
        if not names & taken:
            taken |= names
            continue

        try:
            rel_parent = Path(record.original_path).parent.relative_to(input_folder)
            prefix = "__".join(rel_parent.parts) or "root"
        except ValueError:
            prefix = Path(record.original_path).parent.name or "root"

        candidate = f"{prefix}__{record.filename}"
        n = 2
        while names_of(record, candidate) & (taken | original_names):
            candidate = f"{prefix}__{Path(record.filename).stem}__{n}{Path(record.filename).suffix}"
            n += 1

        taken |= names_of(record, candidate)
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
        folder_records = []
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
                folder_records.append(record)
            else:
                skipped_counts[_skipped_bucket(file)] += 1
        records.extend(join_pairs(folder_records))

    make_filenames_unique(records, input_folder)

    skipped_total = sum(skipped_counts.values())
    logger.info(f"Ingested {len(records)} images.")
    pairs = sum(r.jpeg_path is not None for r in records)
    if pairs:
        logger.info(f"{pairs} of them are a RAW and its JPEG, treated as one photo.")
    if skipped_total > 0:
        details = ", ".join(f"{k} x{v}" for k, v in sorted(skipped_counts.items()))
        logger.info(f"Skipped {skipped_total} non-image files: {details}")
    else:
        logger.info("Skipped 0 non-image files.")
    return records
