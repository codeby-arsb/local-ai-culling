"""
Finds people, faces and possible distractions in every photo of a folder with SAM 3,
and saves what the checker needs. Reads the photos only; results go to one .jsonl file.

python docs/experiments/context/detect.py MODEL_DIR PHOTOS_DIR OUT.jsonl [--limit N] [--names FILE]
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Everyday words, so the list suits any photographer and not one shoot.
PROMPTS = ["person", "face", "trash can", "vehicle", "pole", "sign"]
SIDE = 1008
START, END = 49406, 49407


class Words:
    """
    CLIP's word list, read directly from tokenizer.json. With transformers 5, mlx-vlm 0.8.6
    turns every prompt into the same meaningless codes, and then almost nothing is found.
    """

    def __init__(self, model_dir):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))

    def __call__(self, text, max_length=32, **_):
        ids = np.zeros((len(text), max_length), dtype=np.int64)
        mask = np.zeros_like(ids)
        ids[:] = END
        for i, words in enumerate(text):
            codes = [c for c in self.tokenizer.encode(words).ids if c not in (START, END)]
            codes = [START, *codes[:max_length - 2], END]
            ids[i, :len(codes)], mask[i, :len(codes)] = codes, 1
        return {"input_ids": ids, "attention_mask": mask}


def make_predictor(model_dir, threshold=0.4):
    from mlx_vlm.models.sam3.generate import Sam3Predictor
    from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
    from mlx_vlm.utils import load_model

    processor = Sam3Processor.from_pretrained(str(model_dir))
    processor._tokenizer = Words(model_dir)
    return Sam3Predictor(load_model(Path(model_dir)), processor, score_threshold=threshold)


def load(path):
    img = Image.open(path)
    img.draft("RGB", (SIDE * 2, SIDE * 2))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    return img


def find(predictor, img, prompts):
    """
    Same steps as mlx-vlm's predict_multi, but outlines are only drawn for words that were
    found, which takes about half the time.
    """
    import mlx.core as mx
    from mlx_vlm.models.sam3.generate import DetectionResult, nms

    det = predictor.model.detector_model
    pixels = mx.array(predictor.processor.preprocess_image(img)["pixel_values"])
    levels = det.vision_encoder(pixels)
    levels = list(levels[:-1])
    place = det._pos_enc(levels[-1])
    b, hf, wf, d = levels[-1].shape
    seen, place = levels[-1].reshape(b, hf * wf, d), place.reshape(b, hf * wf, d)
    mx.eval(seen, place, levels)
    boxes, masks, scores, labels = [], [], [], []
    for word in prompts:
        text, text_mask = predictor._get_input_embeddings(word)
        encoded = det.detr_encoder(seen, place, text, text_mask)
        hs, ref, presence = det.detr_decoder(
            vision_features=encoded, inputs_embeds=text, vision_pos_encoding=place,
            text_mask=text_mask, spatial_shape=(hf, wf))
        logits = det.dot_product_scoring(hs, text, text_mask)[-1].reshape(-1)
        score = mx.sigmoid(logits) * mx.sigmoid(presence[-1].reshape(-1)[0])
        mx.eval(score, encoded, hs, ref)
        if score.max().item() <= predictor.score_threshold:
            continue
        drawn = det.mask_decoder(hs[-1], levels, encoder_hidden_states=encoded,
                                 prompt_features=text, prompt_mask=text_mask)["pred_masks"]
        keep = np.array(score) > predictor.score_threshold
        c = np.array(ref[-1])[0][keep]
        xyxy = np.concatenate([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], axis=1)
        w, h = img.size
        small = np.array(drawn)[0][keep]
        full = np.stack([cv2.resize(m, (w, h)) > 0 for m in small])
        r = nms(DetectionResult(np.clip(xyxy, 0, 1) * [w, h, w, h], full, np.array(score)[keep]))
        boxes += list(r.boxes)
        masks += list(r.masks)
        scores += list(r.scores)
        labels += [word] * len(r.scores)
    return DetectionResult(boxes, masks, scores, labels)


def describe(img, result):
    """Per found thing: label, score, box (0-1), area share, sharpness and brightness."""
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    w, h = img.size
    found = []
    for box, mask, score, label in zip(result.boxes, result.masks, result.scores, result.labels):
        inside = mask.astype(bool)
        if inside.sum() < 30:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        found.append({
            "label": label, "score": round(float(score), 3),
            "box": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
            "area": round(float(inside.mean()), 5),
            "sharp": round(float(np.percentile(detail[inside], 90)), 2),
            "light": round(float(gray[inside].mean()), 1),
        })
    return {"size": [w, h], "sharp": round(float(np.percentile(detail, 90)), 2),
            "light": round(float(gray.mean()), 1), "found": found}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("photos")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--names", help="text file with the file names to read, one per line")
    a = ap.parse_args()

    predictor = make_predictor(a.model)
    out = Path(a.out)
    done = {json.loads(x)["name"] for x in out.read_text().splitlines()} if out.exists() else set()
    files = sorted(p for p in Path(a.photos).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg") and p.name[0] != ".")
    if a.names:
        wanted = set(Path(a.names).read_text().splitlines())
        files = [p for p in files if p.name in wanted]
    files = [p for p in files if p.name not in done][: a.limit]
    start = time.perf_counter()
    with ThreadPoolExecutor(3) as pool, open(out, "a", encoding="utf-8") as f:
        for begin in range(0, len(files), 12):
            batch = files[begin:begin + 12]
            for path, img in zip(batch, pool.map(load, batch)):
                row = {"name": path.name, **describe(img, find(predictor, img, PROMPTS))}
                f.write(json.dumps(row) + "\n")
            f.flush()
            n = begin + len(batch)
            if begin % 120 == 0:
                print(f"{n}/{len(files)}  {(time.perf_counter() - start) / n:.2f} s per photo", flush=True)
    print(f"done: {len(files)} photos, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
