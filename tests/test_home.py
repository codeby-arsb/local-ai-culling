"""The home page: choosing a folder, following the analysis, switching shoots safely."""

import json
import time

import pytest
from fastapi.testclient import TestClient

import culler.dashboard.feedback_server as fs
import culler.dashboard.home as home

# Stands in for main.py: prints its messages and writes the two files that make a shoot.
FAKE_MAIN = """
import argparse, json, pathlib, sys, time
p = argparse.ArgumentParser(); p.add_argument("--input"); p.add_argument("--output"); a = p.parse_args()
src, out = pathlib.Path(a.input), pathlib.Path(a.output)
print("2026-01-01 10:00:00,000 [INFO] culler: Analysing 4 photos with 2 worker processes")
print("2026-01-01 10:00:00,000 [INFO] culler: Analysed 2/4 photos (3s elapsed, about 90s left)")
if (src / "wait").exists(): time.sleep(60)
if (src / "break").exists(): print("no space left"); sys.exit(1)
names = sorted(f.name for f in src.glob("DSC*.jpg"))
(out / "session.json").write_text(json.dumps({"dataset_name": src.name, "dataset_id": src.name, "image_count": len(names)}))
(out / "final_export.csv").write_text("Filename,Decision,Duplicate Group,Source Path\\n" + "".join(f"{n},REVIEW,,{src / n}\\n" for n in names))
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    script = tmp_path / "fake_main.py"
    script.write_text(FAKE_MAIN, encoding="utf-8")
    monkeypatch.setattr(home, "MAIN_SCRIPT", script)
    monkeypatch.setattr(home, "_job", None)
    monkeypatch.setattr(fs, "_OUTPUT_DIR", None)
    monkeypatch.setenv("CULLER_SHOOTS_DIR", str(tmp_path / "shoots"))
    yield TestClient(fs.app)
    if home._job:
        home._job.stop()


def _photos(folder, *extra):
    folder.mkdir(parents=True)
    for name in ("DSC1.jpg", "DSC2.jpg", "._DSC1.jpg", "notes.txt", *extra):
        (folder / name).write_bytes(b"x")
    return str(folder)


def _wait(client, done=lambda j: j["state"] != "running"):
    for _ in range(200):
        job = client.get("/api/home/progress").json()
        if done(job):
            return job
        time.sleep(0.05)
    raise AssertionError(f"Still waiting: {job}")


def _analyse(client, path):
    assert client.post("/api/home/analyse", json={"path": path}).status_code == 200
    return _wait(client)


def test_choose_analyse_open(client, tmp_path):
    path = _photos(tmp_path / "Wedding")
    assert client.get("/").status_code == 200
    assert client.get("/api/cull/moments").status_code == 404  # nothing open yet
    found = client.post("/api/home/check", json={"path": f" '{path}' "}).json()
    assert (found["name"], found["photos"], found["shoot"]) == ("Wedding", 2, None)

    job = _analyse(client, path)
    assert job["state"] == "finished"
    assert client.post("/api/home/open", json={"id": job["id"]}).status_code == 200
    data = client.get("/api/cull/moments").json()
    assert (data["shoot"], data["id"], len(data["moments"])) == ("Wedding", job["id"], 2)
    # The same folder leads back to the same shoot
    assert client.post("/api/home/check", json={"path": path}).json()["shoot"]["id"] == job["id"]


def test_same_folder_name_gets_its_own_shoot(client, tmp_path):
    first = _analyse(client, _photos(tmp_path / "a" / "DCIM"))
    second = _analyse(client, _photos(tmp_path / "b" / "DCIM"))
    assert first["id"] != second["id"]
    assert len(client.get("/api/home").json()["shoots"]) == 2


def test_a_stale_tab_cannot_change_another_shoot(client, tmp_path):
    a, b = (_analyse(client, _photos(tmp_path / n))["id"] for n in ("A", "B"))
    client.post("/api/home/open", json={"id": b})
    keep = {"decisions": {"DSC1.jpg": "KEEP"}, "active_ms": 1}  # both shoots have a DSC1
    assert client.post("/api/cull/decide", json=keep, headers={"X-Shoot": a}).status_code == 409
    assert client.get("/api/images/DSC1.jpg", params={"s": a}).status_code == 409
    assert client.get("/api/cull/moments").json()["moments"][0]["frames"][0]["decision"] is None
    assert client.post("/api/cull/decide", json=keep, headers={"X-Shoot": b}).status_code == 200


def test_progress_stop_and_only_one_at_a_time(client, tmp_path):
    path = _photos(tmp_path / "Slow", "wait")
    client.post("/api/home/analyse", json={"path": path})
    job = _wait(client, lambda j: j["done"])
    assert (job["step"], job["done"], job["total"], job["seconds_left"]) == ("Looking at each photo", 2, 4, 90)
    assert client.post("/api/home/analyse", json={"path": path}).status_code == 409
    assert client.post("/api/home/stop", json={}).json()["state"] == "stopped"
    assert client.get("/api/home").json()["shoots"] == []


def test_failure_shows_the_last_messages(client, tmp_path):
    job = _analyse(client, _photos(tmp_path / "Bad", "break"))
    assert job["state"] == "failed" and "no space left" in job["log"]


@pytest.mark.parametrize("path", ["", "relative/folder", "/no/such/folder"])
def test_wrong_folders_are_explained(client, path):
    r = client.post("/api/home/check", json={"path": path})
    assert r.status_code == 400 and r.json()["message"]


def test_results_and_empty_folders_are_refused(client, tmp_path):
    (tmp_path / "shoots" / "X").mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    for folder in (tmp_path / "shoots" / "X", tmp_path, tmp_path / "empty"):
        assert client.post("/api/home/check", json={"path": str(folder)}).status_code == 400


def test_other_websites_are_refused(client):
    other = client.post("/api/home/stop", json={}, headers={"Origin": "https://example.com"})
    own = client.post("/api/home/stop", json={}, headers={"Origin": "http://testserver"})
    assert (other.status_code, own.status_code) == (403, 200)


def test_progress_lines_of_the_real_pipeline():
    job = home.Job.__new__(home.Job)
    job.step, job.done, job.total, job.left = "", 0, 0, None
    seen = []
    for text in ("Scanning /p for supported images...", "Aesthetic score: 0/124 photos",
                 "Aesthetic score: 48/124 photos (about 12s left)", "Generating Scene Intelligence metadata..."):
        job.read_line(f"2026-01-01 10:00:00,000 [INFO] culler.x: {text}\n")
        seen.append((job.step, job.done, job.total, job.left))
    assert seen == [("Finding your photos", 0, 0, None), ("Finding out what each photo shows", 0, 124, None),
                    ("Finding out what each photo shows", 48, 124, 12), ("Grouping similar photos", 0, 0, None)]


def test_cover_is_the_first_photo_of_the_set(client, tmp_path):
    job = _analyse(client, _photos(tmp_path / "Wedding"))
    cover = f"/api/home/cover/{job['id']}"
    assert client.get(cover).status_code == 404  # no previews yet
    internal = tmp_path / "shoots" / "Wedding" / ".internal"
    (internal / "previews").mkdir()
    (internal / "previews" / "one.jpg").write_bytes(b"first")
    (internal / "previews" / "two.jpg").write_bytes(b"second")
    (internal / "preview_index.json").write_text(json.dumps({"DSC1.jpg": "one.jpg", "DSC2.jpg": "two.jpg"}))
    assert client.get(cover).content == b"first"
    (internal / "final_set.json").write_text(json.dumps({"groups": [{"chosen": ["DSC2.jpg"]}]}))
    assert client.get(cover).content == b"second"
    assert client.get("/api/home/cover/nope").status_code == 404
