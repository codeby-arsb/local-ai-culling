"""A RAW and its JPEG are one photo from import to export. The RAW files here are stand-ins holding JPEG data."""

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import culler.dashboard.feedback_server as fs
import culler.engine.io.preview as preview
from culler.ai.classification import classify_records
from culler.ai.duplicates import group_duplicates
from culler.cull.moments import known_photos
from culler.dashboard.home import count_photos
from culler.engine.io.export import run_final_export
from culler.engine.io.ingestion import ingest_folder
from culler.engine.pipeline import analyse_records, preview_modules


def _shot(folder, *names, second=0, scene=0):
    """The same picture, taken at the same time, under each of these names."""
    folder.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(scene).integers(0, 255, (8, 12, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9003] = f"2026:01:01 10:{scene:02d}:{second:02d}"
    buf = io.BytesIO()
    Image.fromarray(pixels).resize((600, 400)).save(buf, "JPEG", exif=exif)
    for name in names:
        (folder / name).write_bytes(buf.getvalue())


def _found(folder):
    return {r.filename: r.jpeg_path and Path(r.jpeg_path).name for r in ingest_folder(folder)}


def _export(photos, out):
    cache = out / ".internal" / "previews"
    cache.mkdir(parents=True)
    records, _ = analyse_records(ingest_folder(photos), cache, workers=1, modules_factory=preview_modules)
    records = classify_records(group_duplicates(records))
    preview.write_preview_index(records, out / ".internal")
    run_final_export(records, out)
    return records


def _names(folder):
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def raw_reader(monkeypatch):
    monkeypatch.setattr(preview, "open_raw_embedded_image", lambda path: Image.open(path).convert("RGB"))


@pytest.fixture
def shoot(tmp_path, monkeypatch, raw_reader):
    photos, out = tmp_path / "photos", tmp_path / "out"
    for i in range(1, 5):
        _shot(photos, f"DSC{i}.ARW", f"DSC{i}.JPG", scene=i)
    _export(photos, out)
    monkeypatch.setattr(fs, "_OUTPUT_DIR", str(out))
    monkeypatch.setattr(fs, "_taste_library", lambda: None)
    return photos, out, TestClient(fs.app)


def test_a_pair_is_one_photo_whatever_the_case(tmp_path):
    _shot(tmp_path, "DSC1.ARW", "dsc1.jpg", "DSC2.nef", "DSC2.JPEG")
    assert _found(tmp_path) == {"DSC1.ARW": "dsc1.jpg", "DSC2.nef": "DSC2.JPEG"}
    assert count_photos(tmp_path) == 2


def test_what_stays_separate(tmp_path):
    _shot(tmp_path / "raw", "A.ARW")
    _shot(tmp_path / "jpg", "A.JPG")  # another folder
    _shot(tmp_path, "B.ARW", "B.DNG", "B.JPG")  # two RAW files
    _shot(tmp_path, "C.ARW", "C-edit.jpg", "C.png")
    _shot(tmp_path, "D.ARW", second=0)
    _shot(tmp_path, "D.JPG", second=5)  # only the name is the same
    found = _found(tmp_path)
    assert len(found) == 10 and not any(found.values())


def test_missing_raw_capture_time_comes_from_the_jpeg(tmp_path):
    _shot(tmp_path, "A.JPG", scene=3)
    (tmp_path / "A.CR3").write_bytes(b"unreadable")
    [record] = ingest_folder(tmp_path)
    assert record.filename == "A.CR3" and record.exif.capture_time.minute == 3


def test_unreadable_raw_is_shown_through_its_jpeg(tmp_path):
    _shot(tmp_path / "photos", "A.JPG")
    (tmp_path / "photos" / "A.CR3").write_bytes(b"unreadable")
    [record] = _export(tmp_path / "photos", tmp_path / "out")
    assert record.preview_path and record.crop_sharpness is not None


def test_two_cameras_with_the_same_names_lose_nothing(tmp_path, raw_reader):
    photos, out = tmp_path / "photos", tmp_path / "out"
    _shot(photos / "CamA", "DSC1.ARW", "DSC1.JPG", scene=1)
    _shot(photos / "CamB", "DSC1.JPG", scene=2)
    _shot(photos / "CamC", "DSC1.ARW", "DSC1.JPG", scene=3)
    _export(photos, out)
    assert _names(out / "REVIEW") == [
        "CamB__DSC1.JPG", "CamC__DSC1.ARW", "CamC__DSC1.JPG", "DSC1.ARW", "DSC1.JPG"]
    assert (out / "REVIEW" / "DSC1.JPG").samefile(photos / "CamA" / "DSC1.JPG")
    assert (out / "REVIEW" / "CamB__DSC1.JPG").samefile(photos / "CamB" / "DSC1.JPG")


def test_a_reject_takes_both_files(tmp_path, raw_reader):
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    for name in ("A.ARW", "A.JPG"):
        Image.new("RGB", (600, 400)).save(photos / name, "JPEG")
    _export(photos, out)
    assert _names(out / "REJECT") == ["A.ARW", "A.JPG"] and _names(out / "REVIEW") == []
    assert list(known_photos(out)) == ["A.ARW"]


def test_one_decision_hands_over_both_files(shoot):
    photos, out, client = shoot
    before = {p.name: p.read_bytes() for p in photos.iterdir()}
    moments = client.get("/api/cull/moments").json()["moments"]
    assert [[f["filename"] for f in m["frames"]] for m in moments] == [[f"DSC{i}.ARW"] for i in range(1, 5)]

    client.post("/api/cull/decide", json={"decisions": {"DSC1.ARW": "KEEP", "DSC2.ARW": "KEEP"}})
    (photos / "DSC2.JPG").unlink()
    result = client.post("/api/cull/copy-keepers", json={"stars": 4}).json()
    assert (result["copied"], result["missing"], result["unrated"]) == (3, 1, 0)
    assert _names(out / "KEEP") == ["DSC1.ARW", "DSC1.JPG", "DSC1.xmp", "DSC2.ARW", "DSC2.xmp"]
    assert b'xmp:Rating="4"' in (out / "KEEP" / "DSC1.JPG").read_bytes()
    assert 'xmp:Rating="4"' in (out / "KEEP" / "DSC1.xmp").read_text()
    again = client.post("/api/cull/copy-keepers", json={"stars": 4}).json()
    assert (again["copied"], again["already_there"], again["no_longer_keepers"]) == (0, 3, 0)

    assert client.post("/api/cull/rate-originals", json={"stars": 4}).json()["rated"] == 2
    after = {p.name: p.read_bytes() for p in photos.iterdir() if p.suffix != ".xmp"}
    assert after == {n: b for n, b in before.items() if n != "DSC2.JPG"}


def test_top_photos_never_repeat_a_shot(shoot):
    _, _, client = shoot
    groups = client.post("/api/cull/set/suggest", json={"target": 8, "pool": "all"}).json()["set"]["groups"]
    assert sorted(f["filename"] for g in groups for f in g["frames"]) == [f"DSC{i}.ARW" for i in range(1, 5)]


def test_zoom_uses_the_jpeg(shoot):
    photos, _, client = shoot
    (photos / "DSC1.JPG").write_bytes(b"the camera's jpeg")
    assert client.get("/api/cull/full/DSC1.ARW").content == b"the camera's jpeg"
