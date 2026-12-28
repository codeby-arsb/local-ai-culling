"""keeps.csv in place of a folder full of copies."""
import csv
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from culler.taste.library import match_keeps

_spec = importlib.util.spec_from_file_location(
    "keeps_to_csv", Path(__file__).resolve().parents[1] / "scripts" / "keeps_to_csv.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

NO_CROP = 'crs:CropTop="0" crs:CropBottom="1" crs:RawFileName="a.jpg"'


def _with_xmp(photo: bytes, text: str) -> bytes:
    block = b"http://ns.adobe.com/xap/1.0/\0" + text.encode()
    return photo[:2] + b"\xff\xe1" + (len(block) + 2).to_bytes(2, "big") + block + photo[2:]


@pytest.fixture
def folders(tmp_path):
    shoot, keeps = tmp_path / "shoot", tmp_path / "shoot_my_keeps"
    (shoot / "day 1").mkdir(parents=True)
    keeps.mkdir()
    photos = {}
    for i, name in enumerate("abcd"):
        path = shoot / "day 1" / f"{name}.jpg"
        Image.new("RGB", (60, 40), (40 * i, 90, 120)).save(path)
        photos[name] = path.read_bytes()
    (shoot / "r.ARW").write_bytes(b"raw picture xmp:Rating=\"0\"")
    return shoot, keeps, photos


def test_list_says_which_copies_hold_something_extra(folders):
    shoot, keeps, photos = folders
    (keeps / "a.JPG").write_bytes(_with_xmp(photos["a"], f'xmp:Rating="5" {NO_CROP}'))
    (keeps / "b.jpg").write_bytes(_with_xmp(photos["b"], 'crs:Exposure2012="+0.99"'))
    (keeps / "c.jpg").write_bytes(photos["d"])
    (keeps / "new.jpg").write_bytes(photos["a"])
    (keeps / "r.ARW").write_bytes(b"raw picture xmp:Rating=\"0\"")
    (keeps / "r.xmp").write_text('<x xmp:Rating="4"/>')
    (keeps / "._a.JPG").write_bytes(b"x")
    before = sorted(p.name for p in keeps.iterdir())
    script.main([str(shoot), str(keeps)])
    assert sorted(p.name for p in keeps.iterdir()) == sorted([*before, "keeps.csv"])  # nothing deleted

    with open(keeps / "keeps.csv", newline="", encoding="utf-8-sig") as f:
        rows = {r["filename"]: r for r in csv.DictReader(f)}
    assert rows["a.jpg"] == {"filename": "a.jpg", "original": "day 1/a.jpg", "stars": "5", "keep_copy_because": ""}
    assert "edits" in rows["b.jpg"]["keep_copy_because"]
    assert "differs" in rows["c.jpg"]["keep_copy_because"]
    assert "no original" in rows["new.jpg"]["keep_copy_because"]
    assert (rows["r.ARW"]["stars"], rows["r.ARW"]["keep_copy_because"]) == ("4", "")
    with pytest.raises(SystemExit):  # an existing list is never replaced
        script.main([str(shoot), str(keeps)])


def test_the_list_alone_teaches_the_same_as_the_copies(folders):
    shoot, keeps, photos = folders
    for name in "ac":
        (keeps / f"{name}.jpg").write_bytes(photos[name])
    everything = [f"{n}.jpg" for n in "abcd"] + ["keeps.jpg"]
    with_copies = match_keeps(everything, keeps)
    script.main([str(shoot), str(keeps)])
    for name in "ac":
        (keeps / f"{name}.jpg").unlink()
    assert match_keeps(everything, keeps) == with_copies == ["a.jpg", "c.jpg"]


def test_a_rejects_folder_gets_its_own_list(folders):
    shoot, keeps, photos = folders
    rejects = keeps.with_name("shoot_my_rejects")
    rejects.mkdir()
    (rejects / "b.jpg").write_bytes(photos["b"])
    script.main([str(shoot), str(rejects)])
    assert [p.name for p in sorted(rejects.iterdir())] == ["b.jpg", "rejects.csv"]


def test_same_name_twice_in_the_shoot_is_refused(folders):
    shoot, keeps, photos = folders
    (shoot / "a.jpg").write_bytes(photos["b"])
    (keeps / "a.jpg").write_bytes(photos["a"])
    with pytest.raises(SystemExit):
        script.main([str(shoot), str(keeps)])
    assert not (keeps / "keeps.csv").exists()
