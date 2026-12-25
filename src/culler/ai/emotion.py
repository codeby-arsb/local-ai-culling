"""
Optional emotion score: how well the people in a photo carry an expression (1 to 5),
from the PortraitAes vision model. Only "Pick for me" uses it; it never rejects a photo.

It takes about 1.6 s per photo on an M5, so only the most promising photos of a shoot are
scored, the best fifth by what earlier shoots taught. Needs a Mac with Apple silicon, the
package in requirements-emotion.txt and the model, which --setup downloads and shrinks.

python -m culler.ai.emotion --setup         download the model (once)
python -m culler.ai.emotion --output OUT    score a shoot analysed earlier
"""

import argparse
import importlib.util
import json
import logging
import math
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

from culler.engine.config import AppConfig, find_model, models_dir

logger = logging.getLogger(__name__)

MODEL_ID = "portraitaes-9b-4bit-emotion-v1"
MODEL_FOLDER = "portraitaes-4bit"
MODEL_REPO = "Junzou/PortraitAes"
SCORES_FILENAME = "emotion_scores.json"
PROMPT_PATH = Path(__file__).parent / "prompts" / "portraitaes_emotion.txt"
INSTALL_HINT = "pip install -r requirements-emotion.txt, then python -m culler.ai.emotion --setup"

SHARE = 0.2  # of the shoot that is scored...
AT_LEAST = 100  # ...but never fewer photos than this
IMAGE_SIDE = 640
SAVE_EVERY = 20
# Checked on seven shoots with known keepers, 20 picks each: 56 of 140 picks were keeps,
# 44 without the emotion score. Photos that were not scored count as a little below average.
WEIGHT = 0.5
UNSCORED = -0.5


def packages_installed() -> bool:
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    return apple and importlib.util.find_spec("mlx_vlm") is not None


def is_enabled() -> bool:
    """emotion.enabled in config.yml: false = never, auto = when the package and model are there."""
    if AppConfig.get("emotion.enabled", "auto") is False:
        return False
    return packages_installed() and (find_model(MODEL_FOLDER) / "config.json").exists()


# --- which photos, and which part of them ----------------------------------------


def shortlist(scores: Mapping[str, float]) -> List[str]:
    """The photos worth the time, best first."""
    ranked = sorted(scores, key=lambda fn: -np.nan_to_num(scores[fn], nan=-np.inf))
    return ranked[:max(AT_LEAST, math.ceil(len(ranked) * SHARE))]


def people_box(faces: Sequence[Sequence[float]], width: int, height: int):
    """The part of the photo with its main people, from head to about the knees."""
    faces = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in faces if x2 > x1 and y2 > y1]
    if not faces:
        return 0, 0, width, height

    def prominence(f):
        off_centre = math.hypot((f[0] + f[2] / 2) / width - 0.5, (f[1] + f[3] / 2) / height - 0.5)
        return math.sqrt(f[2] * f[3]) * (1.4 - off_centre)

    faces.sort(key=prominence, reverse=True)
    main = [f for f in faces if f[2] * f[3] >= 0.35 * faces[0][2] * faces[0][3]][:8]
    return (
        round(max(0, min(x - 2.2 * w for x, _, w, _ in main))),
        round(max(0, min(y - 1.3 * h for _, y, _, h in main))),
        round(min(width, max(x + 3.2 * w for x, _, w, _ in main))),
        round(min(height, max(y + 7.5 * h for _, y, _, h in main))),
    )


def _people(preview: Path, meta: Dict[str, Any]) -> Image.Image:
    with Image.open(preview) as img:
        img = img.convert("RGB")
    size = meta.get("image") or {}
    sx, sy = img.width / (size.get("width") or img.width), img.height / (size.get("height") or img.height)
    faces = [[c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy] for f in meta.get("faces") or [] if (c := f.get("coords"))]
    img = img.crop(people_box(faces, img.width, img.height))
    img.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return img


# --- model -----------------------------------------------------------------------


def load_scorer() -> Callable[[Image.Image], float]:
    """
    The model reads its long instructions once and they are reused for every photo. The
    score is the average of the marks 1 to 5, weighted by how likely the model finds each.
    """
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.cache import KVCache

    model, processor = load(str(find_model(MODEL_FOLDER)))
    language, tokenizer = model.language_model, processor.tokenizer

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt = processor.apply_chat_template(
        [{"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8").strip()},
         {"role": "user", "content": [{"type": "image"}]}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False,
    )
    image_start = encode("<|vision_start|>")[0]
    marks = mx.array([encode(str(d))[0] for d in range(1, 6)])
    question = mx.array([encode('{"emotion_score": ')])
    instructions = None

    def copy_of(cache):
        fresh = language.make_cache()
        for new, old in zip(fresh, cache):
            if isinstance(old, KVCache):
                new.keys = mx.array(old.keys[..., :old.offset, :])
                new.values = mx.array(old.values[..., :old.offset, :])
                new.offset = old.offset
            else:
                new.cache = [None if x is None else mx.array(x) for x in old.cache]
        return fresh

    def score(image: Image.Image) -> float:
        nonlocal instructions
        inputs = processor(text=[prompt], images=[image], return_tensors="np")
        ids = mx.array(inputs["input_ids"])
        start = inputs["input_ids"][0].tolist().index(image_start)
        embedded = model.get_input_embeddings(
            ids, mx.array(inputs["pixel_values"]), image_grid_thw=mx.array(inputs["image_grid_thw"])
        )
        positions = embedded.position_ids

        def read(cache, a, b):
            language(ids[:, a:b], inputs_embeds=embedded.inputs_embeds[:, a:b], cache=cache,
                     position_ids=positions[..., a:b])
            mx.eval([c.state for c in cache])

        if instructions is None:
            instructions = language.make_cache()
            for a in range(0, start, 512):
                read(instructions, a, min(start, a + 512))
        cache = copy_of(instructions)
        read(cache, start, ids.shape[1])
        after = int(positions.max().item()) + 1
        at = mx.arange(after, after + question.shape[1])[None, None]
        at = mx.broadcast_to(at, (positions.shape[0], 1, question.shape[1]))
        likely = mx.softmax(language(question, cache=cache, position_ids=at).logits[0, -1][marks].astype(mx.float32))
        return round(float((np.array(likely) * np.arange(1, 6)).sum()), 4)

    return score


def setup() -> Path:
    """Downloads PortraitAes (18 GB) and keeps a 5.6 GB version of it."""
    folder = find_model(MODEL_FOLDER)
    if (folder / "config.json").exists():
        return folder
    from huggingface_hub import snapshot_download
    from mlx_vlm.convert import convert

    folder, part = models_dir() / MODEL_FOLDER, models_dir() / f"{MODEL_FOLDER}.part"
    folder.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder.parent).free < 26e9:
        raise SystemExit("The download needs 26 GB of free space (5.6 GB once it is done).")
    original = models_dir() / "portraitaes.part"
    snapshot_download(MODEL_REPO, local_dir=original)  # carries on where an earlier try stopped
    shutil.rmtree(part, ignore_errors=True)
    convert(str(original), mlx_path=str(part), quantize=True, q_bits=4)
    part.rename(folder)
    shutil.rmtree(original)
    return folder


# --- scores of a shoot -------------------------------------------------------------


def _saved(output_dir: Path) -> Dict[str, float]:
    """{preview file name: score}; a preview's name changes when its photo does."""
    try:
        saved = json.loads((output_dir / ".internal" / SCORES_FILENAME).read_text(encoding="utf-8"))
        return dict(saved["scores"]) if saved.get("model") == MODEL_ID else {}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return {}


def _preview_index(output_dir: Path) -> Dict[str, str]:
    try:
        index = json.loads((output_dir / ".internal" / "preview_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {fn: Path(p).name for fn, p in index.items()}


def emotion_by_name(output_dir: Path) -> Dict[str, float]:
    """{filename: emotion score} for the photos that were scored."""
    saved = _saved(output_dir)
    return {fn: saved[p] for fn, p in _preview_index(output_dir).items() if p in saved} if saved else {}


def add_emotion(scores: Mapping[str, float], emotion: Mapping[str, float]) -> Dict[str, float]:
    """Adds the emotion score to what "Pick for me" ranks by."""
    marks = np.array([emotion[fn] for fn in scores if fn in emotion], dtype=float)
    if len(marks) < 2 or not marks.std():
        return dict(scores)
    values = np.array(list(scores.values()), dtype=float)
    if np.isnan(values).all():
        values = np.zeros(len(values))
    values = np.nan_to_num((values - np.nanmean(values)) / (np.nanstd(values) or 1.0))
    return {
        fn: float(v + WEIGHT * ((emotion[fn] - marks.mean()) / marks.std() if fn in emotion else UNSCORED))
        for fn, v in zip(scores, values)
    }


def score_photos(output_dir: Path, filenames: Sequence[str]) -> int:
    """Scores these photos, reusing earlier scores and saving as it goes. Returns how many are new."""
    internal, saved, index = output_dir / ".internal", _saved(output_dir), _preview_index(output_dir)
    todo = [fn for fn in filenames if fn in index and index[fn] not in saved]
    if not todo:
        return 0
    logger.info(f"Emotion score: 0/{len(todo)} photos")
    scorer, new = load_scorer(), 0
    start = last_note = time.perf_counter()

    def save():
        path = internal / SCORES_FILENAME
        part = path.with_suffix(".tmp")
        part.write_text(json.dumps({"model": MODEL_ID, "scores": saved}), encoding="utf-8")
        part.replace(path)

    for done, fn in enumerate(todo, 1):
        try:
            meta = json.loads((internal / "metadata" / f"{fn}.json").read_text(encoding="utf-8"))
            value = scorer(_people(internal / "previews" / index[fn], meta))
            if math.isfinite(value):
                saved[index[fn]] = value
                new += 1
        except (OSError, ValueError) as e:
            logger.warning(f"Emotion score: could not read {fn}: {e}")
        if done % SAVE_EVERY == 0 or done == len(todo):
            save()
        now = time.perf_counter()
        if done == 1:  # the first photo also waits for the model and its instructions
            start = last_note = now
        elif now - last_note > 5 and done < len(todo):
            left = (now - start) / (done - 1) * (len(todo) - done)
            logger.info(f"Emotion score: {done}/{len(todo)} photos (about {left:.0f}s left)")
            last_note = now
    return new


def score_shoot(output_dir: Path) -> int:
    """Scores the most promising photos of an analysed shoot; a failure never stops the analysis."""
    if not is_enabled():
        return 0
    try:
        from culler.dashboard import cull_api, feedback_server

        feedback_server.open_shoot(output_dir)
        names = [f["filename"] for f in cull_api._pool_frames("all")]
        known = feedback_server.scores_from_earlier_shoots(output_dir)
        new = score_photos(output_dir, shortlist({fn: known.get(fn, np.nan) for fn in names}))
    except Exception as e:
        logger.warning(f"Emotion score skipped, the rest of the analysis is unaffected: {e}")
        return 0
    logger.info(f"Emotion score: {new} photos scored.")
    return new


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m culler.ai.emotion", description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--setup", action="store_true", help="Download the model (18 GB, keeps 5.6 GB)")
    what.add_argument("--output", "-o", help="The shoot's main.py output folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not packages_installed():
        raise SystemExit(f"This needs a Mac with Apple silicon and the extra package: {INSTALL_HINT}")
    if args.setup:
        print(f"The model is ready in {setup()}.")
        return 0
    output_dir = Path(args.output)
    if not (output_dir / "final_export.csv").exists():
        raise SystemExit(f"No analysed shoot in {output_dir}. Run main.py on it first.")
    if not is_enabled():
        raise SystemExit(f"The model is missing or switched off (emotion.enabled in config.yml): {INSTALL_HINT}")
    print(f"Added an emotion score to {score_shoot(output_dir)} photos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
