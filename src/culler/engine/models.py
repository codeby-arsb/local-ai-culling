from datetime import datetime
from enum import Enum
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


class ImageRecord(BaseModel):
    # --- System Metadata ---
    analysis_version: str = "2.0"
    processing_timestamp: Optional[datetime] = None

    # --- File Information ---
    original_path: str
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

    # Legacy technical metrics (kept optional for backward compatibility with inactive modules)
    blur_score: Optional[float] = None
    global_sharpness: Optional[float] = None
    face_sharpness: Optional[float] = None
    eye_sharpness: Optional[float] = None
    underexposure_score: Optional[float] = None
    overexposure_score: Optional[float] = None
    luminance_noise: Optional[float] = None
    color_noise: Optional[float] = None

    # --- 1.5 Editability Engine ---
    editability_score: Optional[float] = None
    editability_confidence: Optional[float] = None
    shadow_recovery_score: Optional[float] = None
    highlight_recovery_score: Optional[float] = None
    recovery_noise: Optional[float] = None
    recovery_failure_reason: Optional[str] = None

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
    eye_confidence: Optional[float] = None

    # --- 3. Composition Metrics (inactive by default) ---
    tilt_angle: Optional[float] = None
    composition_score: Optional[float] = None

    # --- 4. Duplicate / Burst Grouping ---
    duplicate_group_id: Optional[str] = None
    burst_size: Optional[int] = None
    perceptual_hash: Optional[str] = None
    similarity_score: Optional[float] = None

    # --- 5. Classification ---
    classification: str = ClassificationType.UNCLASSIFIED.value
    classification_reasons: List[str] = Field(default_factory=list)

    # --- Telemetry ---
    processing_time_ms: Optional[float] = None

    # --- Transient Data (Not serialized) ---
    image_bgr: Any = Field(default=None, exclude=True)
    image_gray: Any = Field(default=None, exclude=True)

    def get_human_readable_reasons(self) -> str:
        positives: List[str] = []
        warnings: List[str] = []

        if self.eye_state == "Open":
            positives.append("✓ Eyes Open")
        if self.editability_score is not None and self.editability_score >= -5.0:
            positives.append("✓ Excellent Editability")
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

        if self.luminance_noise is not None:
            if self.luminance_noise >= 30.0:
                warnings.append("⚠ High Noise")
            elif self.luminance_noise >= 15.0:
                warnings.append("⚠ Moderate Noise")
        if self.underexposure_score is not None and self.underexposure_score > 20.0:
            warnings.append("⚠ Underexposed")
        if self.overexposure_score is not None and self.overexposure_score > 15.0:
            warnings.append("⚠ Overexposed")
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
