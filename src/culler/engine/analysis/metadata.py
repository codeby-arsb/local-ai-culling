import json
import logging
import os
from typing import List

from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)


def export_metadata(records: List[ImageRecord], output_dir: str):
    """
    Exports per-photo v2 features and face spatial metadata to side-car JSON files.
    Powers Scene Intelligence overlays and downstream feature consumers.
    """
    metadata_dir = os.path.join(output_dir, ".internal", "metadata")
    os.makedirs(metadata_dir, exist_ok=True)

    for record in records:
        if not record.filename:
            continue

        json_path = os.path.join(metadata_dir, f"{record.filename}.json")

        metadata = {
            "schema_version": 2,
            "image": {"width": record.preview_width, "height": record.preview_height},
            "capture_time": record.exif.capture_time.isoformat() if record.exif.capture_time else None,
            "tile_p90_sharpness": record.tile_p90_sharpness,
            "face_count": record.face_count if record.face_count is not None else 0,
            "has_face": bool(record.has_face),
            "smile_mean": record.smile_mean,
            "blink_max": record.blink_max,
            "blink_left": record.blink_left,
            "blink_right": record.blink_right,
            "jaw_open_mean": record.jaw_open_mean,
            "eye_squint_mean": record.eye_squint_mean,
            "gaze_offset_mean": record.gaze_offset_mean,
            "brow_raise_mean": record.brow_raise_mean,
            "eye_state": record.eye_state,
            "aesthetic_score": record.aesthetic_score,
            "faces": [],
            "pose": {},
            "scene": {},
        }

        if record.face_boxes:
            for box in record.face_boxes:
                metadata["faces"].append(
                    {
                        "coords": [box["x1"], box["y1"], box["x2"], box["y2"]],
                        "confidence": box.get("confidence", 0.0),
                        "area_pct": box.get("area_pct", 0.0),
                        "ear": box.get("ear", 0.0),
                        "landmarks": box.get("landmarks", []),
                        "eye_state": box.get("eye_state", "Unknown"),
                        "eye_score": box.get("eye_score", 0.0),
                        "expression_type": box.get("expression_type", "Unknown"),
                        "expression_confidence": box.get("expression_confidence", 0.0),
                        "blink_left": box.get("blink_left", 0.0),
                        "blink_right": box.get("blink_right", 0.0),
                        "smile_score": box.get("smile_score", 0.0),
                        "jaw_open": box.get("jaw_open", 0.0),
                    }
                )

        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, separators=(",", ":"))
        except Exception as e:
            logger.error(f"Failed to write metadata for {record.filename}: {e}")
