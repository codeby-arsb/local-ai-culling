import csv
import errno
import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List

from culler.engine.config import AppConfig
from culler.engine.models import ImageRecord, twin_name

logger = logging.getLogger(__name__)


# errno values meaning "this file system cannot make hardlinks" rather than a one-off failure
_NO_HARDLINK_ERRNOS = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK}


def _different_drive_reason(records: List[ImageRecord], output_dir: Path) -> str:
    """Returns why hardlinks cannot work (photos on another drive), or '' if they may."""
    first = next(
        (r for r in records if r.original_path and os.path.exists(r.original_path)), None
    )
    if first is None:
        return ""
    src_drive = os.path.splitdrive(os.path.abspath(first.original_path))[0].lower()
    dst_drive = os.path.splitdrive(os.path.abspath(output_dir))[0].lower()
    if (src_drive and dst_drive and src_drive != dst_drive) or (
        os.stat(first.original_path).st_dev != os.stat(output_dir).st_dev
    ):
        return "the photos and the output folder are on different drives"
    return ""


def run_final_export(records: List[ImageRecord], output_dir: Path):
    """
    Executes the final export stage, creating KEEP, REVIEW, and REJECT folders
    populated with hardlinks to the original files.
    Also generates final_export.csv, README.txt, and session.json.
    """
    logger.info("Starting Final Export Engine...")

    mode = AppConfig.get("export.mode", "hardlink")
    prefix_rank = AppConfig.get("export.prefix_rank", False)

    # 1. Create output folders. REVIEW/ and REJECT/ are rebuilt on every run;
    # KEEP/ belongs to the photographer and is never emptied.
    dirs = {
        "KEEP": output_dir / "KEEP",
        "REVIEW": output_dir / "REVIEW",
        "REJECT": output_dir / "REJECT",
    }
    for name, d in dirs.items():
        d.mkdir(parents=True, exist_ok=True)
        if name == "KEEP":
            continue
        for f in d.iterdir():
            if f.is_file():
                f.unlink()

    # 2. Hardlinks only work when photos and output are on the same drive, and not at
    # all on exFAT/FAT32 (common for external SSDs and cards). In those cases the
    # folders are skipped; final_export.csv and the dashboard still work.
    links_skipped_reason = ""
    if mode == "hardlink":
        links_skipped_reason = _different_drive_reason(records, output_dir)

    # 3. Categorize and Sort deterministically
    grouped = {"KEEP": [], "REVIEW": [], "REJECT": []}
    for r in records:
        if r.classification in grouped and r.original_path:
            grouped[r.classification].append(r)

    for cls in ["KEEP", "REVIEW", "REJECT"]:
        grouped[cls].sort(key=lambda x: x.filename)

    # 4. Generate Hardlinks and collect CSV data
    csv_data = []

    for cls, cl_records in grouped.items():
        for rank_idx, r in enumerate(cl_records):
            rank = rank_idx + 1

            target_filename = r.filename
            if prefix_rank and cls != "REJECT":
                target_filename = f"{rank:04d}_{r.filename}"

            links = [(r.original_path, dirs[cls] / target_filename)]
            if r.jpeg_path:
                links.append((r.jpeg_path, dirs[cls] / twin_name(target_filename, r.jpeg_path)))

            if mode == "hardlink":
                for source, target_path in links:
                    if links_skipped_reason:
                        break
                    try:
                        os.link(source, target_path)
                    except OSError as e:
                        if e.errno in _NO_HARDLINK_ERRNOS:
                            links_skipped_reason = (
                                "the drive does not support hardlinks (exFAT and FAT32 drives don't)"
                            )
                        else:
                            logger.error(
                                f"Failed to create hardlink for {source}: {e}"
                            )
            else:
                logger.warning(
                    f"Unsupported export mode '{mode}'. Skipping {r.filename}."
                )

            csv_data.append(
                {
                    "Export Rank": rank if cls != "REJECT" else "",
                    "Filename": r.filename,
                    "Decision": cls,
                    "Expression": r.expression_type or "",
                    "Eye State": r.eye_state or "",
                    "Face Count": r.face_count if r.face_count is not None else "",
                    "Reasons": r.get_human_readable_reasons(),
                    "Duplicate Group": r.duplicate_group_id or "",
                    "Burst Size": r.burst_size if r.burst_size is not None else "",
                    "Source Path": r.original_path,
                    "JPEG Path": r.jpeg_path or "",
                }
            )

    if links_skipped_reason:
        logger.warning(
            f"REVIEW/ and REJECT/ were not filled because {links_skipped_reason}. "
            "Your results are in final_export.csv and the dashboard works as usual. "
            "To get the folders too, choose an output folder on the same drive as the photos, "
            "on a drive formatted as APFS, Mac OS Extended or NTFS."
        )

    # 5. Generate CSV
    csv_path = output_dir / "final_export.csv"
    if csv_data:
        fieldnames = list(csv_data[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
        logger.info(f"Saved Final Export CSV to {csv_path}")

    # 6. Generate README.txt
    readme_path = output_dir / "README.txt"
    readme_content = (
        "=======================================\n"
        " Local AI Culling - Export Details\n"
        "=======================================\n\n"
        "This directory contains the culled results of your photoshoot.\n\n"
        "• KEEP is reserved for photographer picks.\n"
        "• REVIEW contains photos that passed automatic defect checks.\n"
        "• REJECT contains photos flagged for clear defects (motion/focus blur, extreme exposure, single-face blink).\n\n"
        "• All exported files are hardlinks. They consume zero additional storage space.\n"
        "• The original photographs remain completely untouched.\n\n"
        "You can import these folders directly into Adobe Lightroom or your editor of choice.\n"
    )
    if links_skipped_reason:
        readme_content += (
            f"\nNOTE: REVIEW/ and REJECT/ are empty for this run because {links_skipped_reason}.\n"
            "Every decision is listed in final_export.csv.\n"
        )
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

    # 7. Generate Session JSON
    dataset_name = "unknown_dataset"
    filenames = sorted([r.filename for r in records if r.filename])
    if records and records[0].original_path:
        dataset_name = Path(records[0].original_path).parent.name

    hash_input = dataset_name + "".join(filenames)
    dataset_id = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]

    session_data = {
        "dataset_name": dataset_name,
        "dataset_id": dataset_id,
        "created_at": datetime.now().isoformat(),
        "image_count": len(filenames),
    }

    session_path = output_dir / "session.json"
    with open(session_path, "w", encoding="utf-8") as f:
        json.dump(session_data, f, indent=4)

    logger.info(f"Generated Session ID: {dataset_id} for dataset '{dataset_name}'")
    logger.info("Final Export Engine complete.")
