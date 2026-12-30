"""
Optional second look at the most promising photos, by the PortraitAes vision model: how
well the people carry an expression, and seven marks from a culling checklist (is the main
face sharp, how does the worst-looking person look, ...), each 1 to 5. The order of the
photos depends on it; it never rejects one. Photos the analysis set aside get a look too: a
candid photo with a real moment and good timing comes back, even when it is soft or the eyes
are closed in a laugh.

It takes about 3.5 s per photo on an M5, so only the best fifth of a shoot, by what earlier
shoots taught, gets both. The other frames of those bursts get the emotion score alone, to
choose the best frame. Needs a Mac with Apple silicon, the
package in requirements-emotion.txt and the model, which --setup downloads and shrinks.

python -m culler.ai.emotion --setup         download the model (once)
python -m culler.ai.emotion --output OUT    score a shoot analysed earlier
"""

import argparse
import functools
import importlib.util
import json
import logging
import math
import platform
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
from PIL import Image

from culler.engine.config import AppConfig, find_model, models_dir

logger = logging.getLogger(__name__)

MODEL_ID = "portraitaes-9b-4bit-emotion-v1"
MODEL_FOLDER = "portraitaes-4bit"
MODEL_REPO = "Junzou/PortraitAes"
SCORES_FILENAME = "emotion_scores.json"
PROMPTS = Path(__file__).parent / "prompts"
EMOTION_KEY = "emotion_score"
INSTALL_HINT = "pip install -r requirements-emotion.txt, then python -m culler.ai.emotion --setup"

SHARE = 0.2  # of the shoot that is scored...
AT_LEAST = 100  # ...but never fewer photos than this
IMAGE_SIDE = 640
SAVE_EVERY = 20
# Checked on seven shoots with known keepers, 20 picks each: 56 of 140 picks were keeps,
# 44 without the emotion score. Photos that were not scored count as a little below average.
WEIGHT = 0.5
UNSCORED = -0.5
# How much each mark of the checklist says about what was kept, learned on seven shoots of one
# photographer. On four later shoots, picking as many photos as were kept (101), it raised
# keeps from 47 to 50 and lowered photos they had rejected from 12 to 9.
CHECKLIST = {
    "face_sharp": 0.224, "subject_clear": -0.068, "moment": -0.076, "weakest_face": 0.330,
    "pose": -0.031, "light": -0.027, "framing": 0.089,
}
# "Does it show something real" and "was the shutter pressed at the wrong instant", 1 to 5. A photo
# set aside comes back when the first is this much higher than the second. On seven older shoots
# that brought back 36 photos, kept as often as any other (6), and left 121 aside with 3 keeps.
TIMING = ("alive", "bad_timing")
RESCUE = 3.0
# Usual differences within a burst, to weigh the ranking and the emotion score equally there.
RANK_SPREAD, EMOTION_SPREAD = 0.328, 0.179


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


def _whole(preview: Path) -> Image.Image:
    with Image.open(preview) as img:
        img = img.convert("RGB")
    img.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
    return img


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


Reader = Callable[[Image.Image], List[float]]


def load_reader() -> Callable[[str, Sequence[str]], Reader]:
    """
    Loads the model once; reader(prompt file, keys) then gives a function that marks a photo
    for each key. The long instructions are read once and reused for every photo. A mark is
    the average of 1 to 5, weighted by how likely the model finds each.
    """
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.cache import KVCache

    model, processor = load(str(find_model(MODEL_FOLDER)))
    language, tokenizer = model.language_model, processor.tokenizer

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    image_start = encode("<|vision_start|>")[0]
    digits = mx.array([encode(str(d))[0] for d in range(1, 6)])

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

    def reader(prompt_file: str, keys: Sequence[str]) -> Reader:
        prompt = processor.apply_chat_template(
            [{"role": "system", "content": (PROMPTS / prompt_file).read_text(encoding="utf-8").strip()},
             {"role": "user", "content": [{"type": "image"}]}],
            add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )
        questions = [mx.array([encode('{"' + key + '": ')]) for key in keys]
        instructions = None

        def marks(image: Image.Image) -> List[float]:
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
            seen = copy_of(instructions)
            read(seen, start, ids.shape[1])
            after = int(positions.max().item()) + 1
            out = []
            for question in questions:
                at = mx.arange(after, after + question.shape[1])[None, None]
                at = mx.broadcast_to(at, (positions.shape[0], 1, question.shape[1]))
                logits = language(question, cache=copy_of(seen), position_ids=at).logits[0, -1][digits]
                likely = np.array(mx.softmax(logits.astype(mx.float32)))
                out.append(round(float((likely * np.arange(1, 6)).sum()), 4))
            return out

        return marks

    return reader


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


def _saved(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    {"scores": {preview: emotion}, "marks": {preview: checklist marks}, "timing": {preview: TIMING marks}};
    a preview's name changes with its photo.
    """
    empty: Dict[str, Dict[str, Any]] = {"scores": {}, "marks": {}, "timing": {}}
    try:
        saved = json.loads((output_dir / ".internal" / SCORES_FILENAME).read_text(encoding="utf-8"))
        if saved.get("model") != MODEL_ID:
            return empty
        marks = saved.get("marks", {}) if saved.get("checklist") == list(CHECKLIST) else {}
        return {"scores": dict(saved["scores"]), "marks": dict(marks), "timing": dict(saved.get("timing", {}))}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return empty


def _preview_index(output_dir: Path) -> Dict[str, str]:
    try:
        index = json.loads((output_dir / ".internal" / "preview_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {fn: Path(p).name for fn, p in index.items()}


def second_look(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    """The saved scores and marks by filename instead of preview."""
    saved, index = _saved(output_dir), _preview_index(output_dir)
    return {kind: {fn: values[p] for fn, p in index.items() if p in values} for kind, values in saved.items()}


def rescued(output_dir: Path) -> Set[str]:
    """Photos the analysis set aside that show a real moment at the right instant."""
    return {fn for fn, (alive, bad) in second_look(output_dir)["timing"].items() if alive - bad >= RESCUE}


def _add(scores: Dict[str, float], values: Mapping[str, float]) -> Dict[str, float]:
    """Adds what a second look found, relative to the photos that got one."""
    found = np.array([values[fn] for fn in scores if fn in values], dtype=float)
    if len(found) < 2 or not found.std():
        return scores
    return {
        fn: float(s + WEIGHT * ((values[fn] - found.mean()) / found.std() if fn in values else UNSCORED))
        for fn, s in scores.items()
    }


def add_second_look(
    scores: Mapping[str, float], bursts: Mapping[str, str], look: Mapping[str, Mapping[str, Any]]
) -> Dict[str, float]:
    """What the photos are ranked by: the scores from earlier shoots plus what the second look found."""
    emotion, marks = look["scores"], look["marks"]
    if not any(fn in emotion for fn in scores):
        return dict(scores)
    values = np.array(list(scores.values()), dtype=float)
    if np.isnan(values).all():
        values = np.zeros(len(values))
    values = np.nan_to_num((values - np.nanmean(values)) / (np.nanstd(values) or 1.0))
    known = dict(zip(scores, values.tolist()))
    # Shoots looked at before the checklist existed only have emotion scores.
    ranked = _add(known, {fn: e for fn, e in emotion.items() if fn in marks} if marks else emotion)
    listed = [fn for fn in scores if fn in marks]
    if len(listed) > 1:
        table = np.array([marks[fn] for fn in listed], dtype=float)
        table = (table - table.mean(axis=0)) / (table.std(axis=0) + 1e-9)
        ranked = _add(ranked, dict(zip(listed, (table @ np.array(list(CHECKLIST.values()))).tolist())))
    return _best_frame_first(ranked, known, bursts, emotion)


def _best_frame_first(
    ranked: Dict[str, float], known: Mapping[str, float], bursts: Mapping[str, str], emotion: Mapping[str, float]
) -> Dict[str, float]:
    """Hands each burst's scores out again so its best frame by ranking and emotion together has the highest."""
    frames = defaultdict(list)
    for fn in ranked:
        frames[bursts[fn]].append(fn)
    for names in frames.values():
        if len(names) < 2 or any(fn not in emotion for fn in names):
            continue
        by_frame = sorted(names, key=lambda fn: -(known[fn] / RANK_SPREAD + emotion[fn] / EMOTION_SPREAD))
        ranked.update(zip(by_frame, sorted((ranked[fn] for fn in names), reverse=True)))
    return ranked


def score_photos(
    output_dir: Path, listed: Sequence[str], mates: Sequence[str] = (), aside: Sequence[str] = (),
    load: Optional[Callable[[], Callable[[str, Sequence[str]], Reader]]] = None,
) -> int:
    """
    Emotion and checklist for the listed photos, emotion alone for the other frames of
    their bursts, timing for the photos set aside. Reuses earlier results and saves as it goes. Returns how many looks were new.
    """
    internal, saved, index = output_dir / ".internal", _saved(output_dir), _preview_index(output_dir)
    todo = [("scores", fn) for fn in [*listed, *mates] if fn in index and index[fn] not in saved["scores"]]
    todo += [("marks", fn) for fn in listed if fn in index and index[fn] not in saved["marks"]]
    todo += [("timing", fn) for fn in aside if fn in index and index[fn] not in saved["timing"]]
    if not todo:
        return 0
    logger.info(f"Emotion score: 0/{len(todo)} photos")
    reader, new = (load or load_reader)(), 0
    emotion_of = reader("portraitaes_emotion.txt", [EMOTION_KEY])
    marks_of = {"marks": reader("checklist.txt", list(CHECKLIST)), "timing": reader("candid.txt", TIMING)}
    start = last_note = time.perf_counter()

    def save():
        path = internal / SCORES_FILENAME
        part = path.with_suffix(".tmp")
        part.write_text(json.dumps({"model": MODEL_ID, "checklist": list(CHECKLIST), **saved}), encoding="utf-8")
        part.replace(path)

    for done, (kind, fn) in enumerate(todo, 1):
        try:
            preview = internal / "previews" / index[fn]
            if kind == "scores":
                meta = json.loads((internal / "metadata" / f"{fn}.json").read_text(encoding="utf-8"))
                values = emotion_of(_people(preview, meta))
            else:
                values = marks_of[kind](_whole(preview))
            if all(math.isfinite(v) for v in values):
                saved[kind][index[fn]] = values[0] if kind == "scores" else values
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
    """Looks again at the most promising photos of an analysed shoot; a failure never stops the analysis."""
    if not is_enabled():
        return 0
    try:
        from culler.cull.moments import set_aside
        from culler.dashboard import cull_api, feedback_server

        feedback_server.open_shoot(output_dir)
        load = functools.cache(load_reader)  # both rounds share one model, freed afterwards
        new = score_photos(output_dir, [], aside=list(set_aside(output_dir)), load=load)
        burst = {f["filename"]: f["burst"] for f in cull_api._pool_frames("all")}
        known = feedback_server.scores_from_earlier_shoots(output_dir)
        listed = shortlist({fn: known.get(fn, np.nan) for fn in burst})
        theirs = {burst[fn] for fn in listed}
        mates = [fn for fn in burst if burst[fn] in theirs and fn not in set(listed)]
        new += score_photos(output_dir, listed, mates, load=load)
    except Exception as e:
        logger.warning(f"Emotion score skipped, the rest of the analysis is unaffected: {e}")
        return 0
    logger.info(f"Emotion score: {new} looks at photos added.")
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
    print(f"Looked again at the best photos ({score_shoot(output_dir)} new looks).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
