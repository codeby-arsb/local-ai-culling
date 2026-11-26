import csv
import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import List

from culler.engine.config import AppConfig
from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)


def run_final_export(records: List[ImageRecord], output_dir: Path):
    """
    Executes the final export stage, creating KEEP, REVIEW, and REJECT folders
    populated with hardlinks to the original files.
    Also generates final_export.csv, README.txt, and session.json.
    """
    logger.info("Starting Final Export Engine...")

    mode = AppConfig.get("export.mode", "hardlink")
    prefix_rank = AppConfig.get("export.prefix_rank", False)

    # 1. Create output folders (keep KEEP/ directory intact for dashboard/manual export)
    dirs = {
        "KEEP": output_dir / "KEEP",
        "REVIEW": output_dir / "REVIEW",
        "REJECT": output_dir / "REJECT",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            if f.is_file():
                f.unlink()

    # 2. Check Volume Restrictions (if mode is hardlink and we have records)
    if mode == "hardlink" and records:
        for r in records:
            if r.original_path and os.path.exists(r.original_path):
                src_stat = os.stat(r.original_path)
                dst_stat = os.stat(output_dir)
                src_drive = os.path.splitdrive(os.path.abspath(r.original_path))[
                    0
                ].lower()
                dst_drive = os.path.splitdrive(os.path.abspath(output_dir))[0].lower()

                if (src_drive and dst_drive and src_drive != dst_drive) or (
                    src_stat.st_dev != dst_stat.st_dev
                ):
                    error_msg = (
                        f"Export aborted: Hardlinks require input and output directories to be on the same storage volume. "
                        f"Input device '{src_stat.st_dev}' ({src_drive or 'primary'}), "
                        f"Output device '{dst_stat.st_dev}' ({dst_drive or 'primary'})."
                    )
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)
                break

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

            target_path = dirs[cls] / target_filename

            if mode == "hardlink":
                try:
                    os.link(r.original_path, target_path)
                except Exception as e:
                    logger.error(
                        f"Failed to create hardlink for {r.original_path}: {e}"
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
                    "Editability": round(r.editability_score, 2)
                    if r.editability_score is not None
                    else "",
                    "Expression": r.expression_type or "",
                    "Eye State": r.eye_state or "",
                    "Face Count": r.face_count if r.face_count is not None else "",
                    "Reasons": r.get_human_readable_reasons(),
                    "Duplicate Group": r.duplicate_group_id or "",
                    "Burst Size": r.burst_size if r.burst_size is not None else "",
                    "Recovery Failure": r.recovery_failure_reason or "",
                    "Source Path": r.original_path,
                }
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
