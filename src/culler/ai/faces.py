import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import cv2
import numpy as np

from culler.ai.face_eye import analyze_blendshapes, get_face_landmarker
from culler.ai.face_eye import eyes_closed as eyes_closed
from culler.engine.config import AppConfig, find_model
from culler.engine.io.preview import open_raw_embedded_image
from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)

YUNET_DOWNLOAD_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".dng"}
EYE_LOOK_KEYS = (
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
)

_face_detector = None


def _resolve_yunet_model_path() -> Optional[Path]:
    p_models = find_model("face_detection_yunet_2023mar.onnx")
    if p_models.exists():
        return p_models

    p_models.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"YuNet face detection model not found. Downloading it once to {p_models}..."
    )
    try:
        urllib.request.urlretrieve(YUNET_DOWNLOAD_URL, str(p_models))
        return p_models
    except Exception as e:
        logger.error(
            f"Failed to download YuNet model: {e}. Skipping face detection."
        )
        return None


def get_face_detector(score_threshold: Optional[float] = None):
    global _face_detector
    thresh = (
        float(score_threshold)
        if score_threshold is not None
        else float(AppConfig.get("faces.detector_score", 0.7))
    )
    if _face_detector is not None:
        if hasattr(_face_detector, "setScoreThreshold"):
            _face_detector.setScoreThreshold(thresh)
        return _face_detector

    model_path = _resolve_yunet_model_path()
    if model_path is None or not model_path.exists():
        return None

    try:
        _face_detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold=thresh,
        )
    except Exception as e:
        logger.error(f"Failed to initialize YuNet face detector: {e}")
        _face_detector = None
    return _face_detector


def _load_raw_embedded_bgr(record: ImageRecord) -> Optional[np.ndarray]:
    """
    Embedded RAW preview at native size, oriented the same way as the cached preview
    (both use open_raw_embedded_image). Returns None if it is missing, unreadable, or
    not larger than the cached preview (then the preview is used as before).
    """
    cached_max_side = max(record.preview_width or 0, record.preview_height or 0)
    if record.image_original_bgr is not None:  # already decoded while making the preview
        if max(record.image_original_bgr.shape[:2]) <= cached_max_side:
            return None
        return record.image_original_bgr
    try:
        image = open_raw_embedded_image(Path(record.original_path))
    except Exception as e:
        logger.debug(f"Could not read embedded preview of {record.filename}: {e}")
        return None
    if image is None:
        return None
    if max(image.size) <= cached_max_side:
        return None
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _load_full_resolution_bgr(record: ImageRecord) -> Optional[np.ndarray]:
    """
    Loads the image for face detection:
      - RAW originals use the camera's embedded preview at its native size (often
        full resolution), falling back to the small cached preview.
      - Standard images read original_path with EXIF orientation applied.
    """
    ext = (record.file_extension or Path(record.original_path).suffix).lower()
    if ext in RAW_EXTENSIONS:
        embedded = _load_raw_embedded_bgr(record)
        if embedded is not None:
            return embedded
        if record.image_bgr is not None:
            return record.image_bgr
        if record.preview_path:
            return cv2.imread(record.preview_path, cv2.IMREAD_COLOR)
        return None

    if record.image_original_bgr is not None:  # already decoded while making the preview
        return record.image_original_bgr

    orig_path = Path(record.original_path)
    if orig_path.exists():
        img = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
        if img is not None:
            return img

    if record.image_bgr is not None:
        return record.image_bgr
    if record.preview_path:
        return cv2.imread(record.preview_path, cv2.IMREAD_COLOR)
    return None


def detect_faces_yunet(
    img_bgr: np.ndarray,
    detector: Any,
    score_threshold: float,
    max_side: int,
) -> List[Dict[str, Any]]:
    """
    Runs YuNet on img_bgr resized so max(h, w) <= max_side, scales boxes back
    to img_bgr coordinates, filters by score >= score_threshold, and sorts by area descending.
    """
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        return []

    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        det_w = max(1, int(round(w * scale)))
        det_h = max(1, int(round(h * scale)))
        det_img = cv2.resize(img_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_w, det_h = w, h
        det_img = img_bgr

    if hasattr(detector, "setInputSize"):
        detector.setInputSize((det_w, det_h))
    if hasattr(detector, "setScoreThreshold"):
        detector.setScoreThreshold(float(score_threshold))

    _, raw_faces = detector.detect(det_img)
    if raw_faces is None or len(raw_faces) == 0:
        return []

    detections: List[Dict[str, Any]] = []
    for row in raw_faces:
        score = float(row[-1])
        if score < score_threshold:
            continue
        bx, by, bw, bh = [float(v) / scale for v in row[:4]]
        x1 = max(0.0, bx)
        y1 = max(0.0, by)
        x2 = min(float(w), bx + bw)
        y2 = min(float(h), by + bh)
        cw = max(1.0, x2 - x1)
        ch = max(1.0, y2 - y1)
        detections.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "box": [x1, y1, cw, ch],
                "score": score,
                "area": cw * ch,
            }
        )

    detections.sort(key=lambda d: d["area"], reverse=True)
    return detections


def crop_and_upscale_face(
    img_bgr: np.ndarray,
    box: List[float],
    margin_ratio: float = 0.30,
    min_short_side: int = 256,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Crops [x, y, bw, bh] with margin_ratio on each side and upscales with cubic
    interpolation if shorter side < min_short_side. Returns (crop_bgr, (x1, y1, x2, y2)).
    """
    h, w = img_bgr.shape[:2]
    bx, by, bw, bh = box
    mx = bw * margin_ratio
    my = bh * margin_ratio
    x1 = max(0, int(round(bx - mx)))
    y1 = max(0, int(round(by - my)))
    x2 = min(w, int(round(bx + bw + mx)))
    y2 = min(h, int(round(by + bh + my)))

    crop = img_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros((min_short_side, min_short_side, 3), dtype=np.uint8), (0, 0, w, h)

    short_side = min(ch, cw)
    if short_side < min_short_side:
        up_scale = float(min_short_side) / float(short_side)
        new_w = max(min_short_side, int(round(cw * up_scale)))
        new_h = max(min_short_side, int(round(ch * up_scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return crop, (x1, y1, x2, y2)


def _select_center_face_index(face_landmarks_list: List[Any]) -> int:
    best_idx = 0
    if len(face_landmarks_list) > 1:
        best_dist = float("inf")
        for idx, lms in enumerate(face_landmarks_list):
            cx = float(np.mean([pt.x for pt in lms]))
            cy = float(np.mean([pt.y for pt in lms]))
            dist = (cx - 0.5) ** 2 + (cy - 0.5) ** 2
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
    return best_idx


def _extract_blendshape_metrics(blendshapes_categories: List[Any]) -> Dict[str, Any]:
    eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(
        blendshapes_categories
    )
    scores = {c.category_name: float(c.score) for c in blendshapes_categories}
    blink = max(raw["blink_left"], raw["blink_right"])
    eye_squint = 0.5 * (
        scores.get("eyeSquintLeft", 0.0) + scores.get("eyeSquintRight", 0.0)
    )
    gaze_offset = max(scores.get(k, 0.0) for k in EYE_LOOK_KEYS)
    brow_raise = scores.get("browInnerUp", 0.0)

    return {
        "eye_state": eye_state,
        "eye_score": float(eye_score),
        "expression_type": expr_type,
        "expression_confidence": float(expr_conf),
        "blink_left": float(raw["blink_left"]),
        "blink_right": float(raw["blink_right"]),
        "smile": float(raw["smile_score"]),
        "blink": float(blink),
        "jaw_open": float(raw["jaw_open"]),
        "eye_squint": float(eye_squint),
        "gaze_offset": float(gaze_offset),
        "brow_raise": float(brow_raise),
    }


def _reset_face_summary(record: ImageRecord) -> None:
    record.face_count = 0
    record.number_of_faces = 0
    record.has_face = False
    record.face_confidence = 0.0
    record.face_boxes = []
    record.primary_face_index = None
    record.largest_face_ratio = None
    record.smile_mean = None
    record.blink_max = None
    record.blink_left = None
    record.blink_right = None
    record.jaw_open_mean = None
    record.eye_squint_mean = None
    record.gaze_offset_mean = None
    record.brow_raise_mean = None
    record.eye_state = None
    record.eye_state_score = None
    record.expression_score = None
    record.expression_confidence = None
    record.expression_type = None
    record.face_visibility_score = None
    record.face_quality_score = None


def process_faces(record: ImageRecord) -> ImageRecord:
    """
    Runs YuNet face detection on original full-res images (up to faces.max_side) or
    cached previews for RAWs, then runs MediaPipe FaceLandmarker on upscaled 30%-margin crops.
    """
    detector_score = float(AppConfig.get("faces.detector_score", 0.7))
    max_side = int(AppConfig.get("faces.max_side", 3000))

    detector = get_face_detector(score_threshold=detector_score)
    if detector is None:
        _reset_face_summary(record)
        return record

    img_bgr = _load_full_resolution_bgr(record)
    if img_bgr is None:
        _reset_face_summary(record)
        return record

    orig_h, orig_w = img_bgr.shape[:2]
    if orig_h == 0 or orig_w == 0:
        _reset_face_summary(record)
        return record

    if record.preview_width is None or record.preview_height is None:
        record.preview_width = orig_w
        record.preview_height = orig_h

    detections = detect_faces_yunet(
        img_bgr,
        detector=detector,
        score_threshold=detector_score,
        max_side=max_side,
    )

    _reset_face_summary(record)
    if not detections:
        return record

    record.face_count = len(detections)
    record.number_of_faces = len(detections)
    record.has_face = True
    record.primary_face_index = 0
    record.face_confidence = float(detections[0]["score"])
    record.largest_face_ratio = float(detections[0]["area"] / float(orig_w * orig_h))

    if record.largest_face_ratio > 0.05:
        record.face_quality_score = 100.0
        record.face_visibility_score = 100.0
    elif record.largest_face_ratio > 0.01:
        record.face_quality_score = 80.0
        record.face_visibility_score = 90.0
    else:
        record.face_quality_score = 50.0
        record.face_visibility_score = 60.0

    landmarker = get_face_landmarker()
    scale_x = float(record.preview_width) / float(orig_w)
    scale_y = float(record.preview_height) / float(orig_h)

    landmark_metrics: List[Dict[str, Any]] = []

    for det in detections:
        crop_bgr, (cx1, cy1, cx2, cy2) = crop_and_upscale_face(
            img_bgr, det["box"], margin_ratio=0.30, min_short_side=256
        )

        landmarks_norm: List[Dict[str, float]] = []
        metrics: Optional[Dict[str, Any]] = None

        if landmarker is not None:
            import mediapipe as mp

            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)

            if res.face_blendshapes and len(res.face_blendshapes) > 0:
                best_idx = (
                    _select_center_face_index(res.face_landmarks)
                    if res.face_landmarks
                    else 0
                )
                metrics = _extract_blendshape_metrics(res.face_blendshapes[best_idx])
                landmark_metrics.append(metrics)

                if res.face_landmarks and best_idx < len(res.face_landmarks):
                    crop_w = max(1, cx2 - cx1)
                    crop_h = max(1, cy2 - cy1)
                    landmarks_norm = [
                        {
                            "x": float((cx1 + lm.x * crop_w) / orig_w),
                            "y": float((cy1 + lm.y * crop_h) / orig_h),
                            "z": float(lm.z),
                        }
                        for lm in res.face_landmarks[best_idx]
                    ]

        area_pct = (det["area"] / float(orig_w * orig_h)) * 100.0
        box_entry: Dict[str, Any] = {
            "x1": int(round(det["x1"] * scale_x)),
            "y1": int(round(det["y1"] * scale_y)),
            "x2": int(round(det["x2"] * scale_x)),
            "y2": int(round(det["y2"] * scale_y)),
            "confidence": float(det["score"]),
            "area_pct": float(area_pct),
            "ear": 0.0,
            "landmarks": landmarks_norm,
            "eye_state": metrics["eye_state"] if metrics else "Unknown",
            "eye_score": metrics["eye_score"] if metrics else 0.0,
            "expression_type": metrics["expression_type"] if metrics else "Unknown",
            "expression_confidence": metrics["expression_confidence"]
            if metrics
            else 0.0,
            "blink_left": metrics["blink_left"] if metrics else 0.0,
            "blink_right": metrics["blink_right"] if metrics else 0.0,
            "smile_score": metrics["smile"] if metrics else 0.0,
            "jaw_open": metrics["jaw_open"] if metrics else 0.0,
        }
        record.face_boxes.append(box_entry)

    if landmark_metrics:
        record.smile_mean = float(np.mean([m["smile"] for m in landmark_metrics]))
        record.blink_max = float(np.max([m["blink"] for m in landmark_metrics]))
        record.jaw_open_mean = float(np.mean([m["jaw_open"] for m in landmark_metrics]))
        record.eye_squint_mean = float(
            np.mean([m["eye_squint"] for m in landmark_metrics])
        )
        record.gaze_offset_mean = float(
            np.mean([m["gaze_offset"] for m in landmark_metrics])
        )
        record.brow_raise_mean = float(
            np.mean([m["brow_raise"] for m in landmark_metrics])
        )

        # Single-face photos populate record-level eye_state and left/right blinks
        if record.face_count == 1:
            primary_m = landmark_metrics[0]
            record.blink_left = float(primary_m["blink_left"])
            record.blink_right = float(primary_m["blink_right"])
            record.eye_state = primary_m["eye_state"]
            record.eye_state_score = primary_m["eye_score"]
            record.expression_type = primary_m["expression_type"]
            record.expression_confidence = primary_m["expression_confidence"]
            record.expression_score = primary_m["smile"]

    return record


def faces_analysis_module():
    def _module(record: ImageRecord) -> ImageRecord:
        return process_faces(record)

    _module.__name__ = "FacesAnalysis"
    return _module
