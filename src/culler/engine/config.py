import logging
from pathlib import Path
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "modules": {
        "eye_state": True,
    },
    "rules": {
        "sharpness_ratio": 0.30,
        "sharpness_window": 41,
        "brightness_min": 12,
        "brightness_max": 245,
    },
    "faces": {
        "detector_score": 0.7,
        "max_side": 3000,
    },
    "expression": {
        "closed_threshold": 0.6,
        "closed_mean_threshold": 0.6,
        "closed_min_threshold": 0.5,
        "mid_blink_threshold": 0.35,
        "mid_blink_threshold_when_smiling": 0.5,
    },
    "export": {
        "mode": "hardlink",
        "prefix_rank": False,
    },
}


class AppConfig:
    _instance = None
    _config: Dict[str, Any] = {}

    @classmethod
    def load(cls, config_path: str = "config.yml"):
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                cls._config = yaml.safe_load(f) or {}
            logger.info(f"Loaded configuration from {config_path}")
        else:
            logger.warning(
                f"Configuration file {config_path} not found. Using defaults."
            )
            cls._config = {}

    @classmethod
    def _lookup(cls, mapping: Dict[str, Any], keys: List[str]):
        val: Any = mapping
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return _MISSING
        return val

    @classmethod
    def get(cls, key: str, default=None):
        keys = key.split(".")
        val = cls._lookup(cls._config, keys)
        if val is not _MISSING and val is not None:
            return val
        default_val = cls._lookup(DEFAULT_CONFIG, keys)
        if default_val is not _MISSING:
            return default_val
        return default


_MISSING = object()
