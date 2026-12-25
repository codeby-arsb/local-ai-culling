"""'Suggest my set': the suggestion, the look-alike groups and saving the choices."""

import json

import numpy as np
import pytest

import culler.dashboard.feedback_server as fs
from culler.cull.final_set import MAX_LOOKALIKES, group_lookalikes, suggest
from tests.test_cull import shoot  # noqa: F401  (fixture)

NAMES = [f"p{i}" for i in range(6)]
BURSTS = ["a", "a", "a", "b", "b", "c"]


def test_one_per_burst_before_any_second_frame():
    scores = [9, 8, 7, 1, 2, 0]
    assert suggest(NAMES, BURSTS, scores, None, 3) == ["p0", "p4", "p5"]
    assert suggest(NAMES, BURSTS, scores, None, 4) == ["p0", "p1", "p4", "p5"]
    assert suggest(NAMES, BURSTS, scores, None, 99) == NAMES


def test_missing_or_equal_scores_still_give_a_set():
    assert len(suggest(NAMES, BURSTS, [np.nan] * 6, None, 3)) == 3


def test_prefers_a_different_looking_photo():
    vectors = np.array([[1, 0, 0], [1, 0.05, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    names = ["best", "twin", "other", "another"]
    assert suggest(names, list("abcd"), [3, 2.9, 1, 0.9], vectors, 3) == ["best", "other", "another"]


def test_every_photo_is_in_exactly_one_small_group():
    rng = np.random.default_rng(0)
    names = [f"p{i}" for i in range(40)]
    bursts = [str(i // 3) for i in range(40)]
    picked = suggest(names, bursts, rng.random(40), None, 4)
    groups = group_lookalikes(names, bursts, rng.random((40, 8)), picked)
    assert sorted(n for g in groups for n in g) == sorted(names)
    assert max(map(len, groups)) <= MAX_LOOKALIKES
    assert all(sum(n in picked for n in g) <= 1 for g in groups)


def test_burst_mates_are_compared_together():
    groups = group_lookalikes(NAMES, BURSTS, None, ["p0", "p4", "p5"])
    assert groups == [["p0", "p1", "p2"], ["p3", "p4"], ["p5"]]


def test_unrelated_photos_are_never_put_together():
    # p0 and p1 show one scene, p2 to p4 another, p5 a third. Every photo is its own burst.
    scene = np.eye(3)[[0, 0, 1, 1, 1, 2]] + np.random.default_rng(2).normal(size=(6, 3)) * 0.02
    groups = group_lookalikes(NAMES, NAMES, scene, ["p0", "p5"], [0] * 6)
    assert groups == [["p0", "p1"], ["p2", "p3", "p4"], ["p5"]]


def test_alike_photos_hours_apart_are_not_one_scene():
    # Cosine 0.92: enough for photos taken together, not for hours apart or unknown times.
    vectors, pair = np.array([[1, 0], [0.92, np.sqrt(1 - 0.92 ** 2)]]), ["p0", "p1"]
    for times, together in (([0, 60], True), ([0, 14400], False), ([0, np.nan], False), (None, False)):
        groups = group_lookalikes(pair, pair, vectors, ["p0"], times)
        assert groups == ([["p0", "p1"]] if together else [["p0"], ["p1"]])
    twins = np.array([[1, 0], [1, 0.01]])
    assert group_lookalikes(pair, pair, twins, ["p0"], [0, 14400]) == [["p0", "p1"]]


@pytest.fixture
def liked(shoot):  # noqa: F811
    photos, out, client = shoot
    everything = {n: "KEEP" for n in ("IMG 2.jpg", "IMG 3.jpg", "IMG 10.jpg", "A.ARW")}
    client.post("/api/cull/decide", json={"decisions": everything})
    return photos, out, client


def _chosen(data):
    return [[f["filename"] for f in g["frames"] if f["decision"] == "KEEP"] for g in data["set"]["groups"]]


def test_suggest_swap_and_copy(liked):
    photos, out, client = liked
    assert client.get("/api/cull/set").json() == {"liked": 4, "set": None}
    data = client.post("/api/cull/set/suggest", json={"target": 3}).json()
    assert sum(map(len, _chosen(data))) == 3
    burst = next(g for g in data["set"]["groups"] if len(g["frames"]) == 2)
    frames = [f["filename"] for f in burst["frames"]]
    assert frames == ["IMG 2.jpg", "IMG 3.jpg"]
    other = next(f["filename"] for f in burst["frames"] if f["decision"] != "KEEP")
    assert client.post("/api/cull/set/choose", json={"frames": frames, "chosen": [other]}).status_code == 200

    data = client.get("/api/cull/set").json()
    assert [other] in _chosen(data) and data["liked"] == 4
    log = [json.loads(line) for line in (out / ".internal" / "final_set_choices.jsonl").read_text().splitlines()]
    assert log[0]["chosen"] == [other] and log[0]["suggested"] != [other]

    result = client.post("/api/cull/copy-keepers", json={"stars": 5, "which": "set"}).json()
    assert result["copied"] == 3
    assert {p.name for p in (out / "FINAL").iterdir()} == {other, "IMG 10.jpg", "A.ARW", "A.xmp"}
    assert not (out / "KEEP").exists()


def test_set_follows_later_changes_to_the_keepers(liked):
    _, _, client = liked
    client.post("/api/cull/decide", json={"decisions": {"A.ARW": "REJECT"}})
    client.post("/api/cull/set/suggest", json={"target": 3})
    client.post("/api/cull/decide", json={"decisions": {"A.ARW": "KEEP", "IMG 10.jpg": "REJECT"}})
    data = client.get("/api/cull/set").json()
    assert data["set"]["new_keepers"] == 1
    assert "IMG 10.jpg" not in [f["filename"] for g in data["set"]["groups"] for f in g["frames"]]


def test_bad_requests_are_refused(liked):
    _, _, client = liked
    assert client.post("/api/cull/set/suggest", json={"target": 0}).status_code == 422
    client.post("/api/cull/set/suggest", json={"target": 2})
    assert client.post("/api/cull/set/choose", json={"frames": ["x"], "chosen": []}).status_code == 409
    client.post("/api/cull/decide", json={"decisions": {n: "REJECT" for n in ("IMG 2.jpg", "IMG 3.jpg", "IMG 10.jpg", "A.ARW")}})
    assert client.post("/api/cull/set/suggest", json={"target": 2}).status_code == 400


def test_new_shoot_in_the_same_folder_sets_the_old_set_aside(tmp_path):
    internal = tmp_path / ".internal"
    internal.mkdir()
    (internal / "feedback_session.json").write_text(json.dumps({"dataset_id": "old", "dataset_name": "Old"}))
    (tmp_path / "session.json").write_text(json.dumps({"dataset_id": "new", "dataset_name": "New"}))
    for name in fs.SHOOT_FILES:
        (internal / name).write_text("{}")
    fs.manage_session(tmp_path)
    assert not any((internal / name).exists() for name in fs.SHOOT_FILES)
    assert len(list(internal.glob("*_Old_*"))) == len(fs.SHOOT_FILES)


def test_pick_for_me_needs_no_culling(shoot):  # noqa: F811
    _, out, client = shoot
    client.post("/api/cull/decide", json={"decisions": {"IMG 10.jpg": "REJECT"}})
    data = client.post("/api/cull/set/suggest", json={"target": 2, "pool": "all"}).json()
    assert data["set"]["pool"] == "all" and data["liked"] == 0
    frames = [f["filename"] for g in data["set"]["groups"] for f in g["frames"]]
    assert sorted(frames) == ["A.ARW", "IMG 2.jpg", "IMG 3.jpg"]  # the rejected photo is left out
    assert sum(map(len, _chosen(data))) == 2
    # Only groups holding a pick are waiting to be checked.
    assert all(g["reviewed"] == (not any(f["decision"] == "KEEP" for f in g["frames"])) for g in data["set"]["groups"])
    result = client.post("/api/cull/copy-keepers", json={"stars": 3, "which": "set"}).json()
    assert result["copied"] == 2
