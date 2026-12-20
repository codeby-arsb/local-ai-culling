"""The optional aesthetic score. Runs without torch; the model itself is stubbed."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from culler.ai import aesthetic
from culler.engine.config import AppConfig
from culler.ranking.__main__ import load_pipeline_features
from culler.ranking.personalize import AESTHETIC_FEATURE, rank_photos, relative_to_shoot
from culler.taste.library import TasteLibrary
from tests.test_taste import _features


def _setting(monkeypatch, value):
    monkeypatch.setattr(AppConfig, "_config", {"aesthetic": {"enabled": value}})


def _records(tmp_path: Path, n: int = 3):
    return [
        SimpleNamespace(filename=f"p{i}.jpg", preview_path=str(tmp_path / f"p{i}.jpg.abc.jpg"), aesthetic_score=None)
        for i in range(n)
    ]


def test_setting_decides_when_it_runs(monkeypatch):
    monkeypatch.setattr(aesthetic, "packages_installed", lambda: True)
    monkeypatch.setattr(aesthetic, "pick_device", lambda: "cpu")
    _setting(monkeypatch, "auto")
    assert not aesthetic.is_enabled()
    _setting(monkeypatch, True)
    assert aesthetic.is_enabled()
    monkeypatch.setattr(aesthetic, "pick_device", lambda: "mps")
    _setting(monkeypatch, "auto")
    assert aesthetic.is_enabled()
    _setting(monkeypatch, False)
    assert not aesthetic.is_enabled()
    monkeypatch.setattr(aesthetic, "packages_installed", lambda: False)
    _setting(monkeypatch, True)
    assert not aesthetic.is_enabled()


def test_scores_are_reused_and_new_photos_added(tmp_path, monkeypatch):
    monkeypatch.setattr(aesthetic, "is_enabled", lambda: True)
    calls = []

    def score(paths, vectors):
        calls.append(len(paths))
        vectors.update({p: np.ones(4, dtype=np.float16) for p in paths})
        return [5.0] * len(paths)

    monkeypatch.setattr(aesthetic, "score_images", score)
    records = _records(tmp_path, 3)
    assert aesthetic.score_records(records, tmp_path) == 3
    assert [r.aesthetic_score for r in records] == [5.0] * 3
    assert aesthetic.score_records(_records(tmp_path, 3), tmp_path) == 3
    assert aesthetic.score_records(_records(tmp_path, 4), tmp_path) == 4
    assert calls == [3, 1]
    assert set(aesthetic.load_vectors(tmp_path)) == {f"p{i}.jpg.abc.jpg" for i in range(4)}
    # Scores saved before vectors existed are completed on the next run.
    (tmp_path / aesthetic.VECTORS_FILENAME).unlink()
    aesthetic.score_records(_records(tmp_path, 4), tmp_path)
    assert calls == [3, 1, 4]


def test_a_failure_never_stops_the_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(aesthetic, "is_enabled", lambda: True)

    def offline(paths, vectors):
        raise OSError("no network")

    monkeypatch.setattr(aesthetic, "score_images", offline)
    records = _records(tmp_path)
    assert aesthetic.score_records(records, tmp_path) == 0
    assert records[0].aesthetic_score is None


def test_add_to_an_earlier_output_and_load_it(tmp_path, monkeypatch):
    internal = tmp_path / ".internal"
    (internal / "metadata").mkdir(parents=True)
    (internal / "previews").mkdir()
    index, rows = {}, []
    for i in range(3):
        fn = f"p{i}.jpg"
        index[fn] = f"{fn}.abc.jpg"
        (internal / "previews" / index[fn]).write_bytes(b"x")
        (internal / "metadata" / f"{fn}.json").write_text(json.dumps({"has_face": True, "smile_mean": 0.5}))
        rows.append({"Filename": fn, "Decision": "REVIEW", "Duplicate Group": ""})
    (internal / "preview_index.json").write_text(json.dumps(index))
    pd.DataFrame(rows).to_csv(tmp_path / "final_export.csv", index=False)
    assert load_pipeline_features(tmp_path)[AESTHETIC_FEATURE].isna().all()

    monkeypatch.setattr(aesthetic, "score_images", lambda paths, vectors: [4.0, 5.0, 6.0])
    assert aesthetic.add_to_output(tmp_path) == (3, 3)
    df = load_pipeline_features(tmp_path)
    assert df[AESTHETIC_FEATURE].tolist() == pytest.approx([-1.0, 0.0, 1.0])
    assert df["smile_mean"].tolist() == [0.5] * 3


def test_relative_to_shoot_handles_missing_and_equal_scores():
    assert relative_to_shoot([None, None]).isna().all()
    assert relative_to_shoot([5.0, 5.0]).tolist() == [0.0, 0.0]
    z = relative_to_shoot([1.0, None, 3.0])
    assert pd.isna(z[1]) and z[0] < 0 < z[2]


def _with_aesthetic(df, good):
    rng = np.random.default_rng(3)
    df = df.copy()
    df[AESTHETIC_FEATURE] = [1.5 if i < good else -0.5 + 0.1 * rng.random() for i in range(len(df))]
    return df


def test_ranking_uses_the_score_only_when_the_shoot_has_it():
    plain = _features(60, "new", 2)
    picks = list(plain["filename"][:8])
    ranked, weights = rank_photos(_with_aesthetic(plain, 16), picks=picks)
    top = set(ranked.sort_values("rank")["filename"].head(8))
    assert top == set(plain["filename"][8:16])
    assert "better-looking" in weights[0]

    empty = plain.assign(**{AESTHETIC_FEATURE: np.nan})
    pd.testing.assert_frame_equal(rank_photos(plain, picks=picks)[0], rank_photos(empty, picks=picks)[0])


def test_library_keeps_the_score_and_accepts_shoots_without_it():
    lib = TasteLibrary()
    scored = _with_aesthetic(_features(60, "a", 1), 25)
    lib.add_shoot("a", "With score", scored)
    lib.import_keeps("a", scored["filename"][:25])
    old = _features(60, "b", 2)
    lib.add_shoot("b", "Without score", old)
    lib.import_keeps("b", old["filename"][:5])
    rows = lib.training_rows()
    assert int(rows[AESTHETIC_FEATURE].notna().sum()) == 60

    current = _with_aesthetic(_features(60, "new", 4), 15)
    ranked, _ = rank_photos(current, picks=[], background=rows)
    top = set(ranked.sort_values("rank")["filename"].head(15))
    assert top == set(current["filename"][:15])
    # ... and a shoot without scores can still be ranked from a library that has them
    rank_photos(_features(60, "new", 4), picks=[], background=rows)


def test_model_matches_the_published_layout():
    pytest.importorskip("torch")
    state = aesthetic._build_model().state_dict()
    assert len(state) == 306
    assert tuple(state["transformer.resblocks.23.attn.in_proj_weight"].shape) == (3072, 1024)
    assert tuple(state["head.7.weight"].shape) == (1, 16)
