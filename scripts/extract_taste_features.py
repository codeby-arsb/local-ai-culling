#!/usr/bin/env python3
"""
Extracts per-photo features for the taste-learning experiment, reading photos in place
(nothing is copied, moved, or written next to the originals).

Writes to --out:
  classification.csv   existing v2 features (face/expression, sharpness, bursts, REJECT rules)
  embeddings.npz       image "fingerprints" per photo from local models (CLIP, DINOv2),
                       keyed by filename, L2-normalised
  previews/            1920px previews (cache, reused on reruns)

No hardlink export is done, so this works when photos are on exFAT drives.

Usage:
  python scripts/extract_taste_features.py -i "/Volumes/SSD/shoot" -o workspace/runs/taste_test/shoot
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from culler.ai.classification import classify_records  # noqa: E402
from culler.ai.duplicates import group_duplicates  # noqa: E402
from culler.ai.faces import faces_analysis_module  # noqa: E402
from culler.ai.sharpness import preview_quality_module  # noqa: E402
from culler.engine.config import AppConfig  # noqa: E402
from culler.engine.io.ingestion import ingest_folder  # noqa: E402
from culler.engine.io.preview import preview_generation_module  # noqa: E402
from culler.engine.pipeline import Pipeline  # noqa: E402

logger = logging.getLogger("extract_taste_features")

CSV_COLUMNS = [
    "filename", "original_path", "classification", "classification_reasons",
    "crop_sharpness", "tile_p90_sharpness", "mean_brightness",
    "face_count", "has_face", "largest_face_ratio",
    "smile_mean", "blink_max", "blink_left", "blink_right", "jaw_open_mean",
    "eye_squint_mean", "gaze_offset_mean", "brow_raise_mean",
    "duplicate_group_id", "burst_size", "capture_time", "camera_model", "preview_path",
]


def run_pipeline(input_dir: Path, out_dir: Path) -> pd.DataFrame:
    cache_dir = out_dir / "previews"
    cache_dir.mkdir(parents=True, exist_ok=True)

    records = ingest_folder(input_dir)
    pipeline = Pipeline()
    pipeline.add_module(preview_generation_module(cache_dir))
    pipeline.add_module(preview_quality_module())
    pipeline.add_module(faces_analysis_module())

    t0 = time.perf_counter()
    done: List = []
    for i, r in enumerate(records, 1):
        done.append(pipeline.process(r))
        if i % 100 == 0 or i == len(records):
            dt = time.perf_counter() - t0
            logger.info(f"  analysed {i}/{len(records)} ({dt / i:.2f}s/photo)")
    done = group_duplicates(done)
    done = classify_records(done)

    rows = []
    for r in done:
        row = {c: getattr(r, c, None) for c in CSV_COLUMNS}
        row["classification_reasons"] = " | ".join(r.classification_reasons or [])
        row["capture_time"] = r.exif.capture_time.isoformat() if r.exif and r.exif.capture_time else ""
        row["camera_model"] = r.exif.camera_model if r.exif else ""
        rows.append(row)
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(out_dir / "classification.csv", index=False)
    return df


def _device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def embed_clip(paths: List[str], batch: int = 32) -> np.ndarray:
    import open_clip
    import torch
    from PIL import Image

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    dev = _device()
    model = model.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(dev)
            f = model.encode_image(ims).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out)


def embed_dino(paths: List[str], batch: int = 32) -> np.ndarray:
    import timm
    import torch
    from PIL import Image

    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
    )
    cfg = timm.data.resolve_data_config({}, model=model)
    cfg["input_size"] = (3, 224, 224)
    tf =timm.data.create_transform(**cfg)
    dev = _device()
    model = model.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(dev)
            f = model(ims).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, type=Path)
    ap.add_argument("-o", "--out", required=True, type=Path)
    ap.add_argument("--skip-pipeline", action="store_true", help="reuse existing classification.csv")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    AppConfig.load(str(REPO_ROOT / "config.yml"))
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.skip_pipeline:
        df = pd.read_csv(args.out / "classification.csv", dtype={"duplicate_group_id": str})
    else:
        df = run_pipeline(args.input, args.out)
    logger.info(f"Pipeline features: {len(df)} photos in {time.perf_counter() - t0:.0f}s")

    ok = df[df["preview_path"].notna()]
    paths = ok["preview_path"].tolist()
    emb: Dict[str, np.ndarray] = {"filenames": np.array(ok["filename"].tolist())}
    for name, fn in (("clip", embed_clip), ("dino", embed_dino)):
        t1 = time.perf_counter()
        emb[name] = fn(paths)
        logger.info(f"{name} embeddings {emb[name].shape} in {time.perf_counter() - t1:.0f}s")
    np.savez_compressed(args.out / "embeddings.npz", **emb)
    logger.info(f"Done in {time.perf_counter() - t0:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
