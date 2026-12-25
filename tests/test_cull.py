"""The moment-by-moment culling page: moments, decisions, undo, ratings and copies."""

import csv
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageChops

import culler.dashboard.feedback_server as fs
from culler.cull.final_set import most_alike
from culler.cull.moments import load_moments, summarise
from culler.cull.ratings import TOOL_MARK, copy_keepers, jpeg_with_rating, rate_originals
from culler.taste.library import TasteLibrary

PHOTOS = [("IMG 10.jpg", "b", "10:00:09"), ("IMG 2.jpg", "a", "10:00:01"), ("IMG 3.jpg", "a", "10:00:02"), ("A.ARW", "c", "11:00:00")]


def _jpeg(**save_args) -> bytes:
    buf = io.BytesIO()
    Image.effect_noise((64, 48), 80).convert("RGB").save(buf, "JPEG", **save_args)
    return buf.getvalue()


def _shoot(tmp_path, timed=True):
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    (out / ".internal" / "metadata").mkdir(parents=True)
    with open(out / "final_export.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["Filename", "Decision", "Duplicate Group", "Source Path"])
        writer.writeheader()
        for name, group, time in PHOTOS:
            (photos / name).write_bytes(_jpeg() if name.endswith("jpg") else b"raw data")
            writer.writerow({"Filename": name, "Decision": "REVIEW", "Duplicate Group": group, "Source Path": photos / name})
            faces = [{"coords": [600, 100, 700, 200], "area_pct": 2}, {"coords": [100, 100, 200, 200], "area_pct": 1}]
            meta = {"image": {"width": 1000, "height": 500}, "faces": faces, "capture_time": f"2026-01-01T{time}" if timed else None}
            (out / ".internal" / "metadata" / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return photos, out


@pytest.fixture
def shoot(tmp_path, monkeypatch):
    photos, out = _shoot(tmp_path)
    monkeypatch.setattr(fs, "_OUTPUT_DIR", str(out))
    return photos, out, TestClient(fs.app)


def _names(moments):
    return [[f["filename"] for f in m["frames"]] for m in moments]


def test_moments_are_whole_bursts_in_order(tmp_path):
    _, out = _shoot(tmp_path)
    moments = load_moments(out, {"IMG 2.jpg": "KEEP", "IMG 3.jpg": "SKIPPED"})
    assert _names(moments) == [["IMG 2.jpg", "IMG 3.jpg"], ["IMG 10.jpg"], ["A.ARW"]]
    assert [f["decision"] for f in moments[0]["frames"]] == ["KEEP", None]
    assert moments[0]["frames"][0]["faces"] == [[0.1, 0.2, 0.2, 0.4], [0.6, 0.2, 0.7, 0.4]]


def test_outputs_without_capture_time_use_natural_name_order(tmp_path):
    _, out = _shoot(tmp_path, timed=False)
    assert _names(load_moments(out, {})) == [["A.ARW"], ["IMG 2.jpg", "IMG 3.jpg"], ["IMG 10.jpg"]]


def test_decide_then_undo(shoot):
    _, _, client = shoot
    decide = {"decisions": {"IMG 2.jpg": "KEEP", "IMG 3.jpg": "REJECT"}, "active_ms": 1500}
    assert client.post("/api/cull/decide", json=decide).status_code == 200
    data = client.get("/api/cull/moments").json()
    assert [f["decision"] for f in data["moments"][0]["frames"]] == ["KEEP", "REJECT"]
    undo = {"decisions": {"IMG 2.jpg": "UNDONE", "IMG 3.jpg": "UNDONE"}, "active_ms": 500}
    assert client.post("/api/cull/decide", json=undo).status_code == 200
    data = client.get("/api/cull/moments").json()
    assert [f["decision"] for f in data["moments"][0]["frames"]] == [None, None]
    assert data["active_seconds"] == 2.0


def test_bad_decisions_are_refused(shoot):
    _, out, client = shoot
    for decisions in ({"nope.jpg": "KEEP"}, {"IMG 2.jpg": "MAYBE"}, {}):
        assert client.post("/api/cull/decide", json={"decisions": decisions}).status_code == 400
    assert not (out / ".internal" / "photographer_feedback.csv").exists()


def test_undo_clears_the_taste_library_too(tmp_path):
    import pandas as pd

    library = TasteLibrary(tmp_path / "library")
    library.add_shoot("s", "Shoot", pd.DataFrame({"filename": ["a.jpg"], "smile_mean": [0.5]}))

    def stored():
        with library._connect() as conn:
            return conn.execute("SELECT decision FROM photos").fetchone()[0]

    library.record_decisions("s", {"a.jpg": "KEEP"})
    assert stored() == "KEEP"
    library.record_decisions("s", {"a.jpg": "UNDONE"})
    assert stored() is None


def test_other_websites_cannot_reach_the_dashboard(shoot):
    _, _, client = shoot
    assert client.get("/cull").status_code == 200
    assert client.get("/cull", headers={"Host": "evil.example"}).status_code == 400


def test_full_size_only_serves_photos_of_this_shoot(shoot):
    photos, _, client = shoot
    assert client.get("/api/cull/full/IMG 2.jpg").content == (photos / "IMG 2.jpg").read_bytes()
    assert client.get("/api/cull/full/other.jpg").status_code == 404


def test_sidecars_never_replace_another_apps_file(tmp_path):
    raws = [tmp_path / n for n in ("a.ARW", "b.ARW", "c.DNG", "gone.ARW")]
    for p in raws[:3]:
        p.write_bytes(b"raw")
    (tmp_path / "b.xmp").write_text("edits made in another app")
    assert rate_originals(raws, [], 4) == {"rated": 1, "skipped_existing": 1, "not_raw": 1, "missing": 1}
    assert 'xmp:Rating="4"' in (tmp_path / "a.xmp").read_text()
    assert (tmp_path / "b.xmp").read_text() == "edits made in another app"
    # No longer keepers: ours goes back to 0 stars, theirs stays.
    rate_originals([], raws, 4)
    assert 'xmp:Rating="0"' in (tmp_path / "a.xmp").read_text()
    assert (tmp_path / "b.xmp").read_text() == "edits made in another app"


@pytest.mark.parametrize("xmp", [
    None,
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="1" a="b"/></rdf:RDF></x:xmpmeta>',
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description a="b"/></rdf:RDF></x:xmpmeta>',
])
def test_jpeg_rating_leaves_the_picture_alone(xmp):
    data = _jpeg(**({"xmp": xmp} if xmp else {}))
    rated = jpeg_with_rating(data, 5)
    assert rated.count(b'xmp:Rating="5"') == 1 and b'xmp:Rating="1"' not in rated
    assert (xmp is None) or b'a="b"' in rated
    scan = data.index(b"\xff\xdb")
    assert rated.endswith(data[scan:])
    assert ImageChops.difference(Image.open(io.BytesIO(data)), Image.open(io.BytesIO(rated))).getbbox() is None


def test_not_a_jpeg_is_not_rated():
    assert jpeg_with_rating(b"not a jpeg", 5) is None


def test_finish_copies_keepers_and_leaves_originals(shoot):
    photos, out, client = shoot
    assert client.post("/api/cull/copy-keepers", json={"stars": 2}).status_code == 400
    before = {p.name: p.read_bytes() for p in photos.iterdir()}
    client.post("/api/cull/decide", json={"decisions": {"IMG 2.jpg": "KEEP", "IMG 3.jpg": "REJECT"}})
    client.post("/api/cull/decide", json={"decisions": {"A.ARW": "KEEP"}})
    result = client.post("/api/cull/copy-keepers", json={"stars": 2}).json()
    assert (result["copied"], result["unrated"]) == (2, 0)
    assert {p.name for p in (out / "KEEP").iterdir()} == {"IMG 2.jpg", "A.ARW", "A.xmp"}
    assert b'xmp:Rating="2"' in (out / "KEEP" / "IMG 2.jpg").read_bytes()
    assert {p.name: p.read_bytes() for p in photos.iterdir()} == before
    again = client.post("/api/cull/copy-keepers", json={"stars": 2}).json()
    assert (again["copied"], again["already_there"]) == (0, 2)


def test_copy_refuses_when_the_disk_is_nearly_full(tmp_path, monkeypatch):
    source = tmp_path / "a.jpg"
    source.write_bytes(_jpeg())
    monkeypatch.setattr("culler.cull.ratings.shutil.disk_usage", lambda _: type("U", (), {"free": 10})())
    with pytest.raises(OSError, match="Not enough space"):
        copy_keepers({"a.jpg": source}, tmp_path / "KEEP", 1)
    assert list((tmp_path / "KEEP").iterdir()) == []


def test_sidecar_is_marked_as_ours(tmp_path):
    (tmp_path / "a.ARW").write_bytes(b"raw")
    rate_originals([tmp_path / "a.ARW"], [], 3)
    assert TOOL_MARK in (tmp_path / "a.xmp").read_text()


def test_more_like_this_is_closest_first():
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0, 0, 1]], dtype=float)
    assert most_alike(["a", "b", "c", "d"], vectors, "a", 2)[0] == "c"
    assert len(most_alike(["a", "b", "c", "d"], vectors, "a", 9)) == 3


def test_more_like_this_and_summary_on_the_page(shoot):
    _, out, client = shoot
    r = client.get("/api/cull/like/IMG 2.jpg")
    assert r.status_code == 200 and set(r.json()["like"]) == {"IMG 10.jpg", "IMG 3.jpg", "A.ARW"}
    assert client.get("/api/cull/like/nope.jpg").status_code == 404
    summary = client.get("/api/cull/moments").json()["summary"]
    assert summary["from"].endswith("10:00:01") and summary["aside"] == []


def test_summary_says_why_photos_were_set_aside(tmp_path):
    rows = [("a", "REJECT", "1", "⚠ Eyes closed"), ("b", "REJECT", "0", "⚠ Much softer than neighbouring shots"),
            ("c", "REVIEW", "6", ""), ("d", "REVIEW", "3", "")]
    with open(tmp_path / "final_export.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Decision", "Face Count", "Reasons"])
        writer.writerows(rows)
    s = summarise(tmp_path)
    assert (s["alone"], s["no_face"], s["few"], s["group"], s["from"]) == (1, 1, 1, 1, None)
    assert [x["why"] for x in s["aside"]] == ["eyes closed", "blurry"]
