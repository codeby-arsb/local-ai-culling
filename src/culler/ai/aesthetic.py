"""
Optional aesthetic score: how good a photo looks in general (roughly 1 to 10), from
the LAION aesthetic predictor on top of OpenAI's CLIP ViT-L/14 image encoder.

It only feeds "Rank by my picks"; it never rejects a photo. It runs on this computer
from the cached previews and needs the extra packages in requirements-aesthetic.txt.

python -m culler.ai.aesthetic --output OUT    add scores to a shoot analysed earlier
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from culler.engine.config import AppConfig, find_model, models_dir

logger = logging.getLogger(__name__)

MODEL_ID = "laion-sac-logos-ava1-l14-v1"
WEIGHTS_FILENAME = "aesthetic_clip_vitl14.safetensors"
CACHE_FILENAME = "aesthetic_scores.json"
VECTORS_FILENAME = "photo_vectors.npz"  # what each photo shows, for finding look-alikes

# Pinned revisions, checked against these SHA-256 sums after download.
CLIP_URL = (
    "https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/"
    "18d0535469bb561bf468d76c1d73aa35156c922b/open_clip_model.safetensors"
)
CLIP_SHA256 = "9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e"
HEAD_URL = (
    "https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/"
    "6934dd81792f086e613a121dbce43082cb8be85e/sac%2Blogos%2Bava1-l14-linearMSE.pth"
)
HEAD_SHA256 = "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0"

INPUT_SIZE = 224
BATCH_SIZE = 16
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

INSTALL_HINT = "pip install -r requirements-aesthetic.txt"


def packages_installed() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "safetensors"))


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_enabled() -> bool:
    """
    aesthetic.enabled in config.yml: false = never, true = always (also on the CPU,
    which is slow), auto = when the extra packages are installed and there is a GPU.
    """
    setting = AppConfig.get("aesthetic.enabled", "auto")
    if setting is False:
        return False
    if not packages_installed():
        if setting is True:
            logger.warning(f"Aesthetic score skipped: extra packages missing ({INSTALL_HINT}).")
        return False
    if setting is not True and pick_device() == "cpu":
        logger.info("Aesthetic score skipped: no GPU found (aesthetic.enabled: true runs it on the CPU).")
        return False
    return True


# --- model ---------------------------------------------------------------------


def _build_model():
    """CLIP ViT-L/14 image encoder plus LAION's head; names match the published weights."""
    import torch
    from torch import nn

    width, layers, heads, out_dim, patch = 1024, 24, 16, 768, 14

    class QuickGELU(nn.Module):
        def forward(self, x):
            return x * torch.sigmoid(1.702 * x)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln_1 = nn.LayerNorm(width)
            self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
            self.ln_2 = nn.LayerNorm(width)
            self.mlp = nn.Sequential()
            self.mlp.add_module("c_fc", nn.Linear(width, width * 4))
            self.mlp.add_module("gelu", QuickGELU())
            self.mlp.add_module("c_proj", nn.Linear(width * 4, width))

        def forward(self, x):
            y = self.ln_1(x)
            x = x + self.attn(y, y, y, need_weights=False)[0]
            return x + self.mlp(self.ln_2(x))

    class Transformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.resblocks = nn.ModuleList(Block() for _ in range(layers))

    class AestheticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, width, patch, stride=patch, bias=False)
            self.class_embedding = nn.Parameter(torch.empty(width))
            self.positional_embedding = nn.Parameter(torch.empty((INPUT_SIZE // patch) ** 2 + 1, width))
            self.ln_pre = nn.LayerNorm(width)
            self.transformer = Transformer()
            self.ln_post = nn.LayerNorm(width)
            self.proj = nn.Parameter(torch.empty(width, out_dim))
            # LAION's head is linear layers with dropout, which does nothing when scoring.
            self.head = nn.ModuleDict({
                str(i): nn.Linear(a, b)
                for i, a, b in ((0, out_dim, 1024), (2, 1024, 128), (4, 128, 64), (6, 64, 16), (7, 16, 1))
            })

        def forward(self, x):
            x = self.conv1(x).flatten(2).transpose(1, 2)
            cls = self.class_embedding.expand(x.shape[0], 1, -1)
            x = self.ln_pre(torch.cat([cls, x], dim=1) + self.positional_embedding)
            for block in self.transformer.resblocks:
                x = block(x)
            x = self.ln_post(x[:, 0]) @ self.proj
            vector = nn.functional.normalize(x.float(), dim=-1)
            x = vector.to(self.proj.dtype)
            for layer in self.head.values():
                x = layer(x)
            return x.squeeze(-1).float(), vector

    with torch.device("meta"):
        return AestheticModel()


def _download(url: str, dest: Path, sha256: str) -> None:
    digest, done, next_note = hashlib.sha256(), 0, 10
    with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total > 50e6 and done * 100 / total >= next_note:
                logger.info(f"  {next_note}% of {total / 1e9:.1f} GB")
                next_note += 10
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"Downloaded file does not match its expected checksum: {url}")


def ensure_weights() -> Path:
    """
    Returns the local weights file. The first time, downloads the published weights
    (1.7 GB), keeps only the image encoder and head at half precision (0.6 GB) and
    deletes the download.
    """
    path = find_model(WEIGHTS_FILENAME)
    if path.exists():
        return path
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    folder = models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    clip_part, head_part = folder / "clip_vitl14.part", folder / "aesthetic_head.part"
    out_part = folder / "aesthetic_weights.part"
    logger.info("Downloading the aesthetic model (1.7 GB, once; takes 0.6 GB afterwards)...")
    try:
        _download(HEAD_URL, head_part, HEAD_SHA256)
        _download(CLIP_URL, clip_part, CLIP_SHA256)
        tensors = {}
        with safe_open(str(clip_part), framework="pt") as f:
            for key in f.keys():
                if key.startswith("visual."):
                    tensors[key[len("visual."):]] = f.get_tensor(key).half().contiguous()
        for key, value in torch.load(head_part, map_location="cpu", weights_only=True).items():
            tensors[key.replace("layers.", "head.", 1)] = value.half().contiguous()
        save_file(tensors, str(out_part))
        out_part.replace(path)
    finally:
        for part in (clip_part, head_part, out_part):
            part.unlink(missing_ok=True)
    return path


def _load_image(path: str) -> Optional[np.ndarray]:
    """CLIP's own preprocessing: shortest side to 224 (bicubic), centre crop, normalise."""
    try:
        with Image.open(path) as img:
            img.draft("RGB", (INPUT_SIZE * 3, INPUT_SIZE * 3))  # cheaper JPEG decode
            img = img.convert("RGB")
            scale = INPUT_SIZE / min(img.size)
            w, h = (max(INPUT_SIZE, round(s * scale)) for s in img.size)
            img = img.resize((w, h), Image.Resampling.BICUBIC)
            left, top = (w - INPUT_SIZE) // 2, (h - INPUT_SIZE) // 2
            img = img.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - _MEAN) / _STD
            return arr.transpose(2, 0, 1)
    except Exception as e:
        logger.warning(f"Aesthetic score: could not read {Path(path).name}: {e}")
        return None


def score_images(paths: Sequence[str], vectors: Optional[Dict[str, np.ndarray]] = None) -> List[Optional[float]]:
    """
    Scores image files; None for any that cannot be read. When vectors is given, CLIP's
    description of each photo is added to it as {path: 768 numbers}.
    """
    import torch
    from safetensors.torch import load_file

    logger.info(f"Aesthetic score: 0/{len(paths)} photos")
    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = _build_model()
    state = {k: v.to(dtype) for k, v in load_file(str(ensure_weights())).items()}
    model.load_state_dict(state, strict=True, assign=True)
    model = model.to(device).eval()

    scores: List[Optional[float]] = [None] * len(paths)
    start = last_note = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for begin in range(0, len(paths), BATCH_SIZE):
            loaded = list(pool.map(_load_image, paths[begin:begin + BATCH_SIZE]))
            good = [i for i, a in enumerate(loaded) if a is not None]
            if good:
                batch = torch.from_numpy(np.stack([loaded[i] for i in good])).to(device, dtype)
                values, described = (t.cpu().numpy() for t in model(batch))
                for i, value, vector in zip(good, values, described):
                    if np.isfinite(value):
                        scores[begin + i] = round(float(value), 4)
                        if vectors is not None:
                            vectors[paths[begin + i]] = vector.astype(np.float16)
            now, done = time.perf_counter(), min(begin + BATCH_SIZE, len(paths))
            if now - last_note > 10 and done < len(paths):
                left = (now - start) / done * (len(paths) - done)
                logger.info(f"Aesthetic score: {done}/{len(paths)} photos (about {left:.0f}s left)")
                last_note = now
    return scores


# --- pipeline ------------------------------------------------------------------


def load_vectors(internal_dir: Path) -> Dict[str, np.ndarray]:
    """{preview file name: CLIP vector} saved by the last scoring run; empty without one."""
    try:
        with np.load(internal_dir / VECTORS_FILENAME, allow_pickle=False) as saved:
            if str(saved["model"]) == MODEL_ID:
                return dict(zip(saved["names"].tolist(), saved["vectors"]))
    except (OSError, ValueError, KeyError):
        pass
    return {}


def score_previews(previews: Dict[str, str], internal_dir: Path) -> Dict[str, float]:
    """
    Scores {filename: preview path}, reusing scores saved by an earlier run (a preview's
    name changes when its photo does). Returns {filename: score}.
    """
    cache_path = internal_dir / CACHE_FILENAME
    cached: Dict[str, float] = {}
    try:
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if saved.get("model") == MODEL_ID:
            cached = saved["scores"]
    except (OSError, ValueError, KeyError, AttributeError):
        pass

    vectors = load_vectors(internal_dir)
    todo = [p for p in previews.values() if Path(p).name not in cached or Path(p).name not in vectors]
    if todo:
        new_vectors: Dict[str, np.ndarray] = {}
        for path, score in zip(todo, score_images(todo, new_vectors)):
            if score is not None:
                cached[Path(path).name] = score
        vectors.update({Path(p).name: v for p, v in new_vectors.items()})
        current = {Path(p).name for p in previews.values()}
        payload = {"model": MODEL_ID, "scores": {k: v for k, v in cached.items() if k in current}}
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        names = sorted(current & set(vectors))
        if names:
            np.savez(
                internal_dir / VECTORS_FILENAME,
                model=MODEL_ID, names=np.array(names), vectors=np.stack([vectors[n] for n in names]),
            )
    return {fn: cached[Path(p).name] for fn, p in previews.items() if Path(p).name in cached}


def score_records(records: Sequence, internal_dir: Path) -> int:
    """Sets record.aesthetic_score where possible; a failure never stops the analysis."""
    if not is_enabled():
        return 0
    try:
        previews = {r.filename: r.preview_path for r in records if r.preview_path}
        scores = score_previews(previews, internal_dir)
    except Exception as e:
        logger.warning(f"Aesthetic score skipped, the rest of the analysis is unaffected: {e}")
        return 0
    for r in records:
        r.aesthetic_score = scores.get(r.filename)
    logger.info(f"Aesthetic score: {len(scores)} of {len(records)} photos scored.")
    return len(scores)


def add_to_output(output_dir: Path) -> Tuple[int, int]:
    """Adds scores to the metadata of a shoot analysed earlier. Returns (scored, photos)."""
    internal = output_dir / ".internal"
    index = json.loads((internal / "preview_index.json").read_text(encoding="utf-8"))
    previews = {fn: str(internal / "previews" / Path(p).name) for fn, p in index.items()}
    previews = {fn: p for fn, p in previews.items() if Path(p).exists()}
    scores = score_previews(previews, internal)
    written = 0
    for fn, score in scores.items():
        meta_path = internal / "metadata" / f"{fn}.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["aesthetic_score"] = score
            meta_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
            written += 1
    return written, len(index)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m culler.ai.aesthetic",
        description="Add the aesthetic score to a shoot that was analysed without it.",
    )
    parser.add_argument("--output", "-o", required=True, help="The shoot's main.py output folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not packages_installed():
        raise SystemExit(f"The extra packages are missing: {INSTALL_HINT}")
    output_dir = Path(args.output)
    if not (output_dir / ".internal" / "preview_index.json").exists():
        raise SystemExit(f"No analysed shoot in {output_dir}. Run main.py on it first.")
    written, total = add_to_output(output_dir)
    print(f"Added an aesthetic score to {written} of {total} photos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
