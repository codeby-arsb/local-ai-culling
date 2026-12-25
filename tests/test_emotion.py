"""The optional emotion score. The model itself is stubbed."""
import json

import numpy as np
import pytest
from PIL import Image

from culler.ai import emotion
from culler.engine.config import AppConfig
from tests.test_cull import shoot  # noqa: F401  (fixture)


def test_only_the_best_fifth_is_scored_but_small_shoots_in_full():
    scores = {f"p{i}": float(i) for i in range(1000)}
    assert emotion.shortlist(scores) == [f"p{i}" for i in range(999, 799, -1)]
    assert len(emotion.shortlist({f"p{i}": np.nan for i in range(60)})) == 60


def test_people_box_follows_the_main_people_and_stays_inside():
    assert emotion.people_box([], 300, 200) == (0, 0, 300, 200)
    # A tiny passer-by at the edge does not widen the crop.
    assert emotion.people_box([[480, 200, 520, 240], [5, 5, 15, 15]], 1000, 800) == (392, 148, 608, 500)
    x1, y1, x2, y2 = emotion.people_box([[0, 0, 200, 200]], 300, 250)
    assert (x1, y1, x2, y2) == (0, 0, 300, 250)


def test_emotion_moves_photos_up_and_unscored_ones_down():
    base = {"a": 1.0, "b": 1.0, "c": 1.0, "d": -3.0}
    out = emotion.add_emotion(base, {"a": 4.0, "b": 2.0})
    assert out["a"] > out["c"] > out["b"] > out["d"]
    assert emotion.add_emotion(base, {}) == base
    unknown = emotion.add_emotion({"a": np.nan, "b": np.nan}, {"a": 4.0, "b": 2.0})
    assert unknown["a"] > unknown["b"]


@pytest.mark.parametrize("setting,ready,expected", [("auto", True, True), ("auto", False, False), (False, True, False)])
def test_setting_and_installation_decide_when_it_runs(tmp_path, monkeypatch, setting, ready, expected):
    monkeypatch.setattr(AppConfig, "_config", {"emotion": {"enabled": setting}})
    monkeypatch.setattr(emotion, "packages_installed", lambda: True)
    monkeypatch.setattr(emotion, "find_model", lambda name: tmp_path / name)
    if ready:
        (tmp_path / emotion.MODEL_FOLDER).mkdir()
        (tmp_path / emotion.MODEL_FOLDER / "config.json").write_text("{}")
    assert emotion.is_enabled() is expected


def test_scores_change_the_picks_are_reused_and_survive_a_crash(shoot, monkeypatch):  # noqa: F811
    _, out, client = shoot
    monkeypatch.setattr(emotion, "is_enabled", lambda: True)
    pool = {f["filename"] for f in _pool()}
    previews, index = out / ".internal" / "previews", {fn: f"{fn}.abc.jpg" for fn in pool}
    previews.mkdir(parents=True, exist_ok=True)
    for name in index.values():
        Image.new("RGB", (60, 40)).save(previews / name)
    (out / ".internal" / "preview_index.json").write_text(json.dumps(index))
    calls = []

    def scorer(image):
        calls.append(image.size)
        return 1.0 + len(calls) % 4

    monkeypatch.setattr(emotion, "load_scorer", lambda: scorer)
    assert emotion.score_shoot(out) == len(pool) == len(calls)
    assert set(emotion.emotion_by_name(out)) == pool
    assert emotion.score_shoot(out) == 0

    best = sorted(pool)[0]
    marks = {name: (5.0 if fn == best else 1.0) for fn, name in emotion._preview_index(out).items()}
    path = out / ".internal" / emotion.SCORES_FILENAME
    path.write_text(json.dumps({"model": emotion.MODEL_ID, "scores": marks}))
    monkeypatch.setattr("culler.dashboard.feedback_server.scores_from_earlier_shoots", lambda d: {})
    body = client.post("/api/cull/set/suggest", json={"target": 1, "pool": "all"}).json()
    assert [f["filename"] for g in body["set"]["groups"] for f in g["frames"] if f["suggested"]] == [best]

    path.write_text("not json")
    assert emotion.emotion_by_name(out) == {}

    def broken():
        raise RuntimeError("out of memory")

    monkeypatch.setattr(emotion, "load_scorer", broken)
    assert emotion.score_shoot(out) == 0


def _pool():
    from culler.dashboard import cull_api

    return cull_api._pool_frames("all")
