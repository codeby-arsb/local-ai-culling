from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ClassificationType(str, Enum):
    KEEP = "KEEP"
    REVIEW = "REVIEW"
    REJECT = "REJECT"
    UNCLASSIFIED = "UNCLASSIFIED"


class ExifData(BaseModel):
    camera_model: Optional[str] = None
    lens_model: Optional[str] = None
    iso: Optional[int] = None
    aperture: Optional[float] = None
    shutter_speed: Optional[str] = None
    focal_length: Optional[float] = None
    capture_time: Optional[datetime] = None


def twin_name(filename: str, jpeg_path: str) -> str:
    """What the JPEG of a RAW+JPEG pair is called wherever its RAW is called filename."""
    return Path(filename).stem + Path(jpeg_path).suffix


class ImageRecord(BaseModel):
    # --- File Information ---
    original_path: str
    jpeg_path: Optional[str] = None  # the camera's JPEG of the same shot, when this is a RAW
    preview_path: Optional[str] = None
    filename: str
    file_extension: str
    preview_width: Optional[int] = None
    preview_height: Optional[int] = None

    # --- EXIF Metadata ---
    exif: ExifData = Field(default_factory=ExifData)

    # --- 1. v2 Preview Quality Metrics ---
    crop_sharpness: Optional[float] = None
    tile_p90_sharpness: Optional[float] = None
    mean_brightness: Optional[float] = None

    # --- 2. Face Metrics (YuNet + MediaPipe blendshapes) ---
    face_count: Optional[int] = None
    has_face: bool = False
    face_confidence: Optional[float] = None
    face_boxes: List[Dict[str, Any]] = Field(default_factory=list)
    primary_face_index: Optional[int] = None
    number_of_faces: Optional[int] = None
    largest_face_ratio: Optional[float] = None

    smile_mean: Optional[float] = None
    blink_max: Optional[float] = None
    blink_left: Optional[float] = None
    blink_right: Optional[float] = None
    jaw_open_mean: Optional[float] = None
    eye_squint_mean: Optional[float] = None
    gaze_offset_mean: Optional[float] = None
    brow_raise_mean: Optional[float] = None

    # --- 2.5 Expression Intelligence ---
    eye_state: Optional[str] = None
    eye_state_score: Optional[float] = None
    expression_score: Optional[float] = None
    expression_confidence: Optional[float] = None
    expression_type: Optional[str] = None
    face_visibility_score: Optional[float] = None
    face_quality_score: Optional[float] = None

    # --- 2.7 Optional aesthetic score (culler.ai.aesthetic), roughly 1 to 10 ---
    aesthetic_score: Optional[float] = None

    # --- 3. Duplicate / Burst Grouping ---
    duplicate_group_id: Optional[str] = None
    burst_size: Optional[int] = None
    perceptual_hash: Optional[str] = None
    similarity_score: Optional[float] = None

    # --- 4. Classification ---
    classification: str = ClassificationType.UNCLASSIFIED.value
    classification_reasons: List[str] = Field(default_factory=list)

    # --- Telemetry ---
    processing_time_ms: Optional[float] = None

    # --- Transient Data (Not serialized) ---
    image_bgr: Any = Field(default=None, exclude=True)
    image_gray: Any = Field(default=None, exclude=True)
    # Full-size image decoded while making the preview, reused by face detection so
    # the original is not decoded a second time. Dropped after each photo.
    image_original_bgr: Any = Field(default=None, exclude=True)

    def get_human_readable_reasons(self) -> str:
        positives: List[str] = []
        warnings: List[str] = []

        if self.eye_state == "Open":
            positives.append("✓ Eyes Open")
        if (
            self.face_visibility_score is not None
            and self.face_visibility_score >= 90.0
        ):
            positives.append("✓ Face Fully Visible")
        if self.expression_type == "Smile":
            positives.append("✓ Smiling")

        # Include explicit v2 rule reasons
        for reason in self.classification_reasons:
            warnings.append(f"⚠ {reason}")

        if self.eye_state in ["Both Eyes Closed", "One Eye Closed", "Closed"]:
            if "⚠ Eyes closed" not in warnings:
                warnings.append("⚠ Eyes Closed")
        if self.eye_state == "Mid Blink":
            warnings.append("⚠ Mid Blink")
        if self.expression_type == "Mouth Open":
            warnings.append("⚠ Mouth Open")
        if self.face_visibility_score is not None and self.face_visibility_score < 90.0:
            warnings.append("⚠ Low Face Visibility")

        return " | ".join(positives + warnings)
