"""The optional emotion score. The model itself is stubbed."""
import json

import numpy as np
import pandas as pd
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


ALONE = {"a": "1", "b": "2", "c": "3", "d": "4"}  # every photo its own burst


def _look(scores=None, marks=None):
    return {"scores": scores or {}, "marks": marks or {}}


def test_emotion_moves_photos_up_and_unscored_ones_down():
    base = {"a": 1.0, "b": 1.0, "c": 1.0, "d": -3.0}
    out = emotion.add_second_look(base, ALONE, _look({"a": 4.0, "b": 2.0}))
    assert out["a"] > out["c"] > out["b"] > out["d"]
    assert emotion.add_second_look(base, ALONE, _look()) == base
    unknown = emotion.add_second_look({"a": np.nan, "b": np.nan}, ALONE, _look({"a": 4.0, "b": 2.0}))
    assert unknown["a"] > unknown["b"]


def test_a_bad_face_in_the_group_costs_places():
    fine = [4.0] * len(emotion.CHECKLIST)
    worse = list(fine)
    worse[list(emotion.CHECKLIST).index("weakest_face")] = 1.0
    out = emotion.add_second_look(
        {"a": 1.0, "b": 1.0, "c": 0.9}, ALONE, _look({"a": 3.0, "b": 3.0, "c": 3.0}, {"a": worse, "b": fine}))
    assert out["b"] > out["a"] and out["b"] > out["c"]


def test_best_frame_of_a_burst_takes_its_highest_score():
    bursts = {"a": "1", "b": "1", "c": "2", "d": "2"}
    ranked = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
    known = {"a": 0.1, "b": 0.0, "c": 0.0, "d": 0.0}
    out = emotion._best_frame_first(dict(ranked), known, bursts, {"a": 2.0, "b": 4.0, "c": 1.0})
    assert (out["a"], out["b"]) == (2.0, 3.0)
    assert (out["c"], out["d"]) == (1.0, 0.0)  # d was not looked at, so nothing to compare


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

    def reader(prompt_file, keys):
        assert (emotion.PROMPTS / prompt_file).is_file()

        def marks(image):
            calls.append(len(keys))
            return [1.0 + len(calls) % 4] * len(keys)
        return marks

    monkeypatch.setattr(emotion, "load_reader", lambda: reader)
    # Only two photos are worth the full look; their burst-mates get the emotion score alone.
    listed = sorted(pool)[:2]
    monkeypatch.setattr(emotion, "shortlist", lambda scores: listed)
    burst = {f["filename"]: f["burst"] for f in _pool()}
    near = {fn for fn in pool if burst[fn] in {burst[x] for x in listed}}
    assert emotion.score_shoot(out) == len(near) + 2 == len(calls)
    assert calls.count(len(emotion.CHECKLIST)) == 2
    look = emotion.second_look(out)
    assert set(look["scores"]) == near and set(look["marks"]) == set(listed)
    assert emotion.score_shoot(out) == 0

    best = sorted(pool)[0]
    marks = {name: (5.0 if fn == best else 1.0) for fn, name in emotion._preview_index(out).items()}
    path = out / ".internal" / emotion.SCORES_FILENAME
    path.write_text(json.dumps({"model": emotion.MODEL_ID, "scores": marks}))
    monkeypatch.setattr("culler.dashboard.feedback_server.scores_from_earlier_shoots", lambda d: {})
    body = client.post("/api/cull/set/suggest", json={"target": 1, "pool": "all"}).json()
    assert [f["filename"] for g in body["set"]["groups"] for f in g["frames"] if f["suggested"]] == [best]

    path.write_text("not json")
    assert emotion.second_look(out) == {"scores": {}, "marks": {}, "timing": {}}

    def broken():
        raise RuntimeError("out of memory")

    monkeypatch.setattr(emotion, "load_reader", broken)
    assert emotion.score_shoot(out) == 0


def _pool():
    from culler.dashboard import cull_api

    return cull_api._pool_frames("all")


def test_a_photo_set_aside_comes_back_for_a_real_moment_at_the_right_instant(shoot, monkeypatch):  # noqa: F811
    from culler.cull import moments

    _, out, client = shoot
    everything = client.post("/api/cull/set/sort").json()["set"]["groups"]
    table = out / "final_export.csv"
    rows = pd.read_csv(table)
    rows.loc[0, ["Decision", "Reasons"]] = ["REJECT", "Much softer than neighbouring shots"]
    rows.to_csv(table, index=False)
    aside = sorted(moments.set_aside(out))
    assert aside and not {f["filename"] for f in _pool()} & set(aside)
    index = {fn: f"{fn}.abc.jpg" for g in everything for fn in (f["filename"] for f in g["frames"])}
    (out / ".internal" / "previews").mkdir(parents=True, exist_ok=True)
    for name in index.values():
        Image.new("RGB", (60, 40)).save(out / ".internal" / "previews" / name)
    (out / ".internal" / "preview_index.json").write_text(json.dumps(index))
    monkeypatch.setattr(emotion, "is_enabled", lambda: True)
    timing, loads = [4.0, 1.5], []

    def load_reader():
        loads.append(1)
        return lambda prompt_file, keys: lambda image: timing if keys == emotion.TIMING else [3.0] * len(keys)

    monkeypatch.setattr(emotion, "load_reader", load_reader)
    emotion.score_shoot(out)
    assert loads == [1]
    assert emotion.rescued(out) == set() and set(moments.reject_reasons(out)) == set(aside)  # 2.5 is not enough

    timing[:] = [4.5, 1.5]
    (out / ".internal" / emotion.SCORES_FILENAME).unlink()
    emotion.score_shoot(out)
    assert emotion.rescued(out) == set(aside) and not moments.reject_reasons(out)
    assert set(aside) <= {f["filename"] for f in _pool()}
    frames = [f for g in client.post("/api/cull/set/sort").json()["set"]["groups"] for f in g["frames"]]
    assert set(aside) <= {f["filename"] for f in frames} and not any(f["why"] for f in frames)
    assert set(aside) <= set(emotion.second_look(out)["scores"])  # and it is ranked like any other photo
