import logging
import math
from pathlib import Path
from typing import Optional
import urllib.request
import mediapipe as mp
from culler.engine.config import AppConfig, find_model

logger = logging.getLogger(__name__)

_landmarker = None


def _resolve_face_landmarker_path() -> Optional[Path]:
    p_models = find_model("face_landmarker.task")
    if p_models.exists():
        return p_models

    p_models.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"MediaPipe Face Landmarker model not found. Downloading it once to {p_models}..."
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
