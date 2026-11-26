import cv2
import logging
import math
from pathlib import Path
from typing import Optional
import urllib.request
import mediapipe as mp
from culler.engine.config import AppConfig
from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)

_landmarker = None


def _resolve_face_landmarker_path() -> Optional[Path]:
    p_models = Path("models") / "face_landmarker.task"
    if p_models.exists():
        return p_models
    p_root = Path("face_landmarker.task")
    if p_root.exists():
        return p_root

    p_models.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "MediaPipe Face Landmarker model not found in models/ or root. "
        "Downloading to models/face_landmarker.task for facial and expression analysis..."
    )
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    try:
        urllib.request.urlretrieve(url, str(p_models))
        return p_models
    except Exception as e:
        logger.error(
            f"Failed to download Face Landmarker model: {e}. Skipping face/eye analysis."
        )
        return None


def get_face_landmarker():
    global _landmarker
    if _landmarker is not None:
        return _landmarker

    model_path = _resolve_face_landmarker_path()
    if model_path is None or not model_path.exists():
        return None

    try:
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=5,
            output_face_blendshapes=True,
        )
        _landmarker = FaceLandmarker.create_from_options(options)
    except Exception as e:
        logger.error(f"Failed to initialize MediaPipe Face Landmarker: {e}")
        _landmarker = None
    return _landmarker


def __getattr__(name):
    if name == "landmarker":
        return get_face_landmarker()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def analyze_blendshapes(blendshapes_categories):
    scores = {c.category_name: c.score for c in blendshapes_categories}

    closed_threshold = AppConfig.get("expression.closed_threshold", 0.6)
    mid_blink_threshold = AppConfig.get("expression.mid_blink_threshold", 0.35)
    mid_blink_threshold_when_smiling = AppConfig.get(
        "expression.mid_blink_threshold_when_smiling", 0.5
    )

    # Expression
    smile_l = scores.get("mouthSmileLeft", 0.0)
    smile_r = scores.get("mouthSmileRight", 0.0)
    jaw_open = scores.get("jawOpen", 0.0)

    smile_score = (smile_l + smile_r) / 2

    # A face counts as smiling when the smile score is above 0.4
    is_smiling = smile_score > 0.4
    effective_mid_blink_threshold = (
        mid_blink_threshold_when_smiling if is_smiling else mid_blink_threshold
    )

    # Eye state
    blink_l = scores.get("eyeBlinkLeft", 0.0)
    blink_r = scores.get("eyeBlinkRight", 0.0)

    if blink_l > closed_threshold and blink_r > closed_threshold:
        eye_state = "Both Eyes Closed"
        eye_score = (blink_l + blink_r) / 2
    elif blink_l > closed_threshold or blink_r > closed_threshold:
        eye_state = "One Eye Closed"
        eye_score = max(blink_l, blink_r)
    elif (
        blink_l > effective_mid_blink_threshold
        or blink_r > effective_mid_blink_threshold
    ):
        eye_state = "Mid Blink"
        eye_score = max(blink_l, blink_r)
    else:
        eye_state = "Open"
        eye_score = 1.0 - max(blink_l, blink_r)

    if smile_score > 0.5 and jaw_open > 0.3:
        expr_type = "Laughing"
        expr_conf = (smile_score + jaw_open) / 2
    elif smile_score > 0.4:
        expr_type = "Smile"
        expr_conf = smile_score
    elif jaw_open > 0.3:
        expr_type = "Mouth Open"
        expr_conf = jaw_open
    else:
        expr_type = "Neutral"
        expr_conf = 1.0 - max(smile_score, jaw_open)

    raw_values = {
        "blink_left": blink_l,
        "blink_right": blink_r,
        "smile_score": smile_score,
        "jaw_open": jaw_open,
    }

    return eye_state, eye_score, expr_type, expr_conf, raw_values


def eyes_closed(
    blink_left: Optional[float],
    blink_right: Optional[float],
    cfg=None,
) -> bool:
    """
    Returns True when the mean of left/right blink scores meets closed_mean_threshold
    and the minimum meets closed_min_threshold.
    """
    if blink_left is None or blink_right is None:
        return False
    bl = float(blink_left)
    br = float(blink_right)
    if math.isnan(bl) or math.isnan(br):
        return False

    if cfg is None:
        mean_thresh = float(AppConfig.get("expression.closed_mean_threshold", 0.6))
        min_thresh = float(AppConfig.get("expression.closed_min_threshold", 0.5))
    elif isinstance(cfg, dict):
        expr = cfg.get("expression", {}) if isinstance(cfg.get("expression"), dict) else {}
        mean_thresh = float(
            expr.get("closed_mean_threshold", cfg.get("closed_mean_threshold", 0.6))
        )
        min_thresh = float(
            expr.get("closed_min_threshold", cfg.get("closed_min_threshold", 0.5))
        )
    else:
        mean_thresh = float(cfg.get("expression.closed_mean_threshold", 0.6))
        min_thresh = float(cfg.get("expression.closed_min_threshold", 0.5))

    return ((bl + br) / 2.0) >= mean_thresh and min(bl, br) >= min_thresh


def process_face_eye(record: ImageRecord) -> ImageRecord:
    landmarker = get_face_landmarker()
    if not record.preview_path or not landmarker:
        return record

    try:
        img_h, img_w = record.preview_height, record.preview_width

        if hasattr(record, "image_bgr") and record.image_bgr is not None:
            img_rgb = cv2.cvtColor(record.image_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        else:
            mp_image = mp.Image.create_from_file(record.preview_path)

        results = landmarker.detect(mp_image)

        record.face_count = 0
        record.face_boxes = []

        if results.face_landmarks:
            record.face_count = len(results.face_landmarks)
            record.number_of_faces = len(results.face_landmarks)

            best_area = 0.0
            best_box = None
            primary_face_idx = -1

            gray_img = (
                record.image_gray
                if hasattr(record, "image_gray") and record.image_gray is not None
                else cv2.imread(record.preview_path, cv2.IMREAD_GRAYSCALE)
            )

            for idx, face_landmarks in enumerate(results.face_landmarks):
                x_min = min([lm.x for lm in face_landmarks]) * img_w
                y_min = min([lm.y for lm in face_landmarks]) * img_h
                x_max = max([lm.x for lm in face_landmarks]) * img_w
                y_max = max([lm.y for lm in face_landmarks]) * img_h

                padding_x = (x_max - x_min) * 0.1
                padding_y = (y_max - y_min) * 0.1
                x1 = max(0, int(x_min - padding_x))
                y1 = max(0, int(y_min - padding_y * 1.5))
                x2 = min(img_w, int(x_max + padding_x))
                y2 = min(img_h, int(y_max + padding_y * 0.5))

                area = (x2 - x1) * (y2 - y1)
                area_pct = (area / (img_w * img_h)) * 100 if img_w * img_h > 0 else 0

                landmarks_list = [
                    {"x": lm.x, "y": lm.y, "z": lm.z} for lm in face_landmarks
                ]

                eye_state, eye_score, expr_type, expr_conf = (
                    "Unknown",
                    0.0,
                    "Unknown",
                    0.0,
                )
                raw_metrics = {
                    "blink_left": 0.0,
                    "blink_right": 0.0,
                    "smile_score": 0.0,
                    "jaw_open": 0.0,
                }
                if results.face_blendshapes and idx < len(results.face_blendshapes):
                    blendshapes = results.face_blendshapes[idx]
                    eye_state, eye_score, expr_type, expr_conf, raw_metrics = (
                        analyze_blendshapes(blendshapes)
                    )

                record.face_boxes.append(
                    {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": 0.99,
                        "area_pct": area_pct,
                        "ear": 0.0,
                        "landmarks": landmarks_list,
                        "eye_state": eye_state,
                        "eye_score": eye_score,
                        "expression_type": expr_type,
                        "expression_confidence": expr_conf,
                        "blink_left": raw_metrics["blink_left"],
                        "blink_right": raw_metrics["blink_right"],
                        "smile_score": raw_metrics["smile_score"],
                        "jaw_open": raw_metrics["jaw_open"],
                    }
                )

                if area > best_area:
                    best_area = area
                    best_box = (x1, y1, x2, y2)
                    primary_face_idx = idx

            record.face_confidence = 0.99
            record.primary_face_index = primary_face_idx
            record.largest_face_ratio = (
                (best_area / (img_w * img_h)) if img_w * img_h > 0 else 0.0
            )

            if primary_face_idx != -1:
                primary_face = record.face_boxes[primary_face_idx]
                record.eye_state = primary_face["eye_state"]
                record.eye_state_score = primary_face["eye_score"]
                record.expression_type = primary_face["expression_type"]
                record.expression_confidence = primary_face["expression_confidence"]

                # We can deduce Face Quality / Visibility broadly from box size
                # Since MediaPipe caught it, it's fairly visible. Let's make a simple heuristic.
                if record.largest_face_ratio > 0.05:
                    record.face_quality_score = 100.0
                    record.face_visibility_score = 100.0
                elif record.largest_face_ratio > 0.01:
                    record.face_quality_score = 80.0
                    record.face_visibility_score = 90.0
                else:
                    record.face_quality_score = 50.0
                    record.face_visibility_score = 60.0

            # Legacy EAR threshold logic removed.

            if best_box is not None and gray_img is not None:
                x1, y1, x2, y2 = best_box
                roi = gray_img[y1:y2, x1:x2]
                if roi.size > 0:
                    record.face_sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())

        else:
            record.face_confidence = 0.0

    except Exception as e:
        logger.error(
            f"Module 'FaceEyeAnalysis' failed on '{record.filename}'. Reason: {str(e)}. Action: Skipping face/eye analysis."
        )

    return record


def face_eye_analysis_module():
    def _module(record: ImageRecord) -> ImageRecord:
        return process_face_eye(record)

    _module.__name__ = "FaceEyeAnalysis"
    return _module
