import logging
import math
import re
from typing import List, Optional

import numpy as np

from culler.ai.face_eye import eyes_closed
from culler.engine.config import AppConfig
from culler.engine.models import ClassificationType, ImageRecord

logger = logging.getLogger(__name__)

REASON_SOFTER = "Much softer than neighbouring shots"
REASON_BLACK = "Nearly black frame"
REASON_WHITE = "Nearly white frame"
REASON_EYES_CLOSED = "Eyes closed"


def natural_filename_key(filename: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", filename or "")
    ]


def capture_order_key(record: ImageRecord):
    """EXIF capture time ascending; ties or missing times fall back to natural filename order."""
    if record.exif and record.exif.capture_time:
        return (
            0,
            record.exif.capture_time.timestamp(),
            natural_filename_key(record.filename),
        )
    return (1, 0.0, natural_filename_key(record.filename))


def _is_finite(val: Optional[float]) -> bool:
    return val is not None and not math.isnan(float(val)) and not math.isinf(float(val))


def _local_window_median(
    values: List[Optional[float]], idx: int, half_window: int
) -> Optional[float]:
    lo = max(0, idx - half_window)
    hi = min(len(values), idx + half_window + 1)
    window_vals = [v for v in values[lo:hi] if v is not None]
    if not window_vals:
        return None
    return float(np.median(window_vals))


def classify_records(records: List[ImageRecord]) -> List[ImageRecord]:
    """
    v2 safe-reject classification:
      Two outcomes only: REJECT or REVIEW (never KEEP).
      REJECT if any rule triggers:
        a) "soft everywhere": crop_ratio < rules.sharpness_ratio AND
           tile_ratio < rules.sharpness_ratio, using local medians over a
           window of rules.sharpness_window nearest photos in capture order
           (ignore missing values; skip if either value is missing or either
           median <= 0).
        b) mean_brightness < rules.brightness_min or > rules.brightness_max.
        c) face_count == 1 and eyes_closed(...) and smile_mean < 0.4.
    """
    logger.info("Starting v2 Safe-Reject Classification...")

    sharpness_ratio = float(AppConfig.get("rules.sharpness_ratio", 0.20))
    sharpness_window = max(1, int(AppConfig.get("rules.sharpness_window", 41)))
    brightness_min = float(AppConfig.get("rules.brightness_min", 12))
    brightness_max = float(AppConfig.get("rules.brightness_max", 245))

    half_window = sharpness_window // 2

    ordered = sorted(records, key=capture_order_key)

    crop_vals = [
        float(r.crop_sharpness) if _is_finite(r.crop_sharpness) else None
        for r in ordered
    ]
    tile_vals = [
        float(r.tile_p90_sharpness) if _is_finite(r.tile_p90_sharpness) else None
        for r in ordered
    ]

    counts = {ClassificationType.REVIEW.value: 0, ClassificationType.REJECT.value: 0}

    for idx, r in enumerate(ordered):
        reasons: List[str] = []

        # Rule (a): soft everywhere (both centre-crop and tile-p90 ratios below threshold)
        curr_crop = crop_vals[idx]
        curr_tile = tile_vals[idx]
        if curr_crop is not None and curr_tile is not None:
            crop_median = _local_window_median(crop_vals, idx, half_window)
            tile_median = _local_window_median(tile_vals, idx, half_window)
            if (
                crop_median is not None
                and crop_median > 0.0
                and tile_median is not None
                and tile_median > 0.0
            ):
                crop_ratio = curr_crop / crop_median
                tile_ratio = curr_tile / tile_median
                if crop_ratio < sharpness_ratio and tile_ratio < sharpness_ratio:
                    reasons.append(REASON_SOFTER)

        # Rule (b): mean grayscale brightness bounds
        if _is_finite(r.mean_brightness):
            br = float(r.mean_brightness)
            if br < brightness_min:
                reasons.append(REASON_BLACK)
            elif br > brightness_max:
                reasons.append(REASON_WHITE)

        # Rule (c): single-face closed eyes (non-smiling)
        if (
            r.face_count == 1
            and eyes_closed(r.blink_left, r.blink_right, AppConfig)
            and _is_finite(r.smile_mean)
            and float(r.smile_mean) < 0.4
        ):
            reasons.append(REASON_EYES_CLOSED)

        if reasons:
            r.classification = ClassificationType.REJECT.value
        else:
            r.classification = ClassificationType.REVIEW.value
        r.classification_reasons = reasons
        counts[r.classification] += 1

    logger.info(
        f"Classification complete. REVIEW: {counts['REVIEW']}, REJECT: {counts['REJECT']}"
    )
    return ordered
