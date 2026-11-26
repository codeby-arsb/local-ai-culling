import logging
import cv2
import numpy as np

from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)


def compute_crop_sharpness(gray: np.ndarray) -> float:
    """Computes Laplacian variance of the central 50% crop (middle half in W and H)."""
    h, w = gray.shape[:2]
    y1, y2 = h // 4, h - (h // 4)
    x1, x2 = w // 4, w - (w // 4)
    crop = gray[y1:y2, x1:x2]
    target = crop if crop.size > 0 else gray
    return float(cv2.Laplacian(target, cv2.CV_64F).var())


def compute_tile_p90_sharpness(gray: np.ndarray) -> float:
    """Computes the 90th percentile of Laplacian variance across an 8x8 tile grid."""
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    ys = np.linspace(0, h, 9, dtype=int)
    xs = np.linspace(0, w, 9, dtype=int)
    tile_vars = []
    for r in range(8):
        y1, y2 = int(ys[r]), int(ys[r + 1])
        if y2 <= y1:
            continue
        for c in range(8):
            x1, x2 = int(xs[c]), int(xs[c + 1])
            if x2 <= x1:
                continue
            tile = gray[y1:y2, x1:x2]
            tile_vars.append(float(cv2.Laplacian(tile, cv2.CV_64F).var()))
    if not tile_vars:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.percentile(tile_vars, 90))


def compute_mean_brightness(gray: np.ndarray) -> float:
    """Computes mean pixel intensity of a grayscale image (0-255)."""
    return float(np.mean(gray))


def process_preview_quality(record: ImageRecord) -> ImageRecord:
    """
    Loads the cached preview (populating transient image_bgr / image_gray if absent),
    records preview dimensions, and computes v2 crop_sharpness, tile_p90_sharpness,
    and mean_brightness.
    """
    if not record.preview_path:
        return record

    try:
        if record.image_bgr is None:
            img_bgr = cv2.imread(record.preview_path, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                record.image_bgr = img_bgr
                record.image_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        gray = record.image_gray
        if gray is None:
            gray = cv2.imread(record.preview_path, cv2.IMREAD_GRAYSCALE)
            record.image_gray = gray

        if gray is None:
            logger.error(
                f"Module 'PreviewQuality' failed on '{record.filename}'. Reason: Preview image could not be loaded."
            )
            return record

        h, w = gray.shape[:2]
        record.preview_height = h
        record.preview_width = w
        record.crop_sharpness = compute_crop_sharpness(gray)
        record.tile_p90_sharpness = compute_tile_p90_sharpness(gray)
        record.mean_brightness = compute_mean_brightness(gray)
    except Exception as e:
        logger.error(
            f"Module 'PreviewQuality' failed on '{record.filename}'. Reason: {e}. Skipping quality metrics."
        )

    return record


def preview_quality_module():
    def _module(record: ImageRecord) -> ImageRecord:
        return process_preview_quality(record)

    _module.__name__ = "PreviewQuality"
    return _module
