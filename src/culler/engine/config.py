import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)

# The repository folder (holding main.py, config.yml and models/) when running from source.
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    """
    Where the face models live: $CULLER_MODELS_DIR if set, else <project>/models, so
    running main.py from another folder does not download the models a second time.
    """
    env = os.environ.get("CULLER_MODELS_DIR")
    if env:
        return Path(env)
    if (PROJECT_ROOT / "main.py").exists():
        return PROJECT_ROOT / "models"
    return Path.cwd() / "models"


def find_model(filename: str) -> Path:
    """Returns the first existing copy of a model file, or the path to download it to."""
    preferred = models_dir() / filename
    for candidate in (preferred, Path("models") / filename, Path(filename)):
        if candidate.exists():
            return candidate
    return preferred

DEFAULT_CONFIG: Dict[str, Any] = {
    "modules": {
        "eye_state": True,
    },
    "rules": {
        "sharpness_ratio": 0.20,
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
    "aesthetic": {
        # "auto": when requirements-aesthetic.txt is installed and there is a GPU
        "enabled": "auto",
    },
    "emotion": {
        # "auto": when requirements-emotion.txt and its model are installed (Apple silicon only)
        "enabled": "auto",
    },
    "taste": {
        # Remember dashboard decisions across shoots in ~/.local-ai-culling/taste.db
        "enabled": True,
    },
}


class AppConfig:
    _instance = None
    _config: Dict[str, Any] = {}
    loaded_path: str = ""

    @classmethod
    def load(cls, config_path: str = "config.yml"):
        path = Path(config_path)
        cls.loaded_path = str(path)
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
