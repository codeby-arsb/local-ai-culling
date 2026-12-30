"""'Suggest my set': the suggestion, the look-alike groups and saving the choices."""

import csv
import json

import numpy as np
import pytest

import culler.dashboard.feedback_server as fs
from culler.cull import final_set
from culler.cull.final_set import (
    MAX_LOOKALIKES,
    best_checked,
    chosen_names,
    group_lookalikes,
    in_order,
    next_to_check,
    shrink_if_few,
    suggest,
)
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


def test_the_best_ten_are_the_first_half_of_the_best_twenty():
    rng = np.random.default_rng(1)
    names, bursts, scores, vectors = [f"p{i}" for i in range(40)], [str(i // 3) for i in range(40)], rng.random(40), rng.random((40, 8))
    order = in_order(names, bursts, scores, vectors)
    assert sorted(order) == sorted(names)
    for n in (1, 10, 20):
        assert order[:n] == in_order(names, bursts, scores, vectors, n)
        assert set(order[:n]) == set(suggest(names, bursts, scores, vectors, n))


def _sort(client):
    return client.post("/api/cull/set/sort", json={}).json()["set"]


def _good(data):
    return {f["filename"] for g in data["groups"] for f in g["frames"] if f["decision"] == "KEEP"}


def _move(client, data, name, good):
    group = next(g for g in data["groups"] if name in [f["filename"] for f in g["frames"]])
    chosen = {f["filename"] for f in group["frames"] if f["decision"] == "KEEP"}
    chosen = chosen | {name} if good else chosen - {name}
    body = {"frames": [f["filename"] for f in group["frames"]], "chosen": sorted(chosen), "moved": name}
    assert client.post("/api/cull/set/choose", json=body).status_code == 200


@pytest.fixture
def one_blurry(shoot):  # noqa: F811
    _, out, client = shoot
    export = out / "final_export.csv"
    rows = export.read_text(encoding="utf-8").splitlines()
    at = rows[0].split(",").index("Decision")
    for i, row in enumerate(rows):
        if row.startswith("IMG 10.jpg"):
            cells = row.split(",")
            cells[at] = "REJECT"
            rows[i] = ",".join(cells)
    export.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out, client


def test_every_photo_is_good_or_not_good(one_blurry):
    _, client = one_blurry
    data = _sort(client)
    frames = {f["filename"]: f for g in data["groups"] for f in g["frames"]}
    assert set(frames) == {"IMG 2.jpg", "IMG 3.jpg", "IMG 10.jpg", "A.ARW"} == set(data["ranked"]) | set(frames)
    assert data["sorted"] and data["top"] is None and len(_good(data)) == 1  # a third of four photos
    # What the analysis set aside is shown with its reason, as not good, and can be brought back.
    assert frames["IMG 10.jpg"]["decision"] == "REJECT" and frames["IMG 10.jpg"]["why"]
    _move(client, data, "IMG 10.jpg", good=True)
    data = client.get("/api/cull/set").json()["set"]
    assert "IMG 10.jpg" in _good(data) and data["ranked"][0] == "IMG 10.jpg"


def test_blurry_photos_with_a_face_are_to_be_checked(one_blurry):
    out, client = one_blurry
    export, meta = out / "final_export.csv", out / ".internal" / "metadata" / "IMG 10.jpg.json"

    def doubtful(reason, faces):
        with open(export, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["Reasons"] = reason if row["Filename"] == "IMG 10.jpg" else ""
        meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")), "faces": faces}), encoding="utf-8")
        with open(export, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return [f["filename"] for g in _sort(client)["groups"] for f in g["frames"] if f["doubtful"]]

    face = [{"coords": [600, 100, 700, 200], "area_pct": 2}]
    assert doubtful("Much softer than neighbouring shots", face) == ["IMG 10.jpg"]
    assert doubtful("Much softer than neighbouring shots", []) == []
    assert doubtful("Eyes closed", face) == []


def test_corrections_survive_sorting_again(shoot):  # noqa: F811
    _, _, client = shoot
    data = _sort(client)
    picked = next(iter(_good(data)))
    other = next(n for n in ("IMG 10.jpg", "A.ARW") if n != picked)
    _move(client, data, picked, good=False)
    _move(client, client.get("/api/cull/set").json()["set"], other, good=True)
    for _ in range(2):
        assert _good(_sort(client)) == {other}


def test_top_number_follows_what_is_put_in_and_taken_out(shoot):  # noqa: F811
    _, out, client = shoot
    data = _sort(client)
    for name in ("IMG 2.jpg", "IMG 3.jpg", "IMG 10.jpg", "A.ARW"):
        _move(client, client.get("/api/cull/set").json()["set"], name, good=True)
    data = client.post("/api/cull/set/top", json={"n": 2}).json()["set"]
    ranked = data["ranked"]
    assert data["top"]["n"] == 2 and len(ranked) == 4

    def copied(which):
        client.post("/api/cull/copy-keepers", json={"stars": 5, "which": which})
        folder = out / {"set": "FINAL", "good": "GOOD"}[which]
        return {p.name for p in folder.iterdir() if p.suffix != ".xmp"}

    # Taking the best one out brings in the third; the last one can be put in by hand.
    data = client.post("/api/cull/set/top", json={"n": 2, "drop": [ranked[0]], "lift": [ranked[3]]}).json()["set"]
    assert copied("set") == {ranked[3], ranked[1]}
    assert copied("good") == set(ranked)
    # Asking for more than there are never brings back what was taken out.
    data = client.post("/api/cull/set/top", json={"n": 9, "drop": [ranked[0]]}).json()["set"]
    assert data["top"]["n"] == 3 and data["ranked"][-1] == ranked[0]
    assert client.post("/api/cull/set/top", json={}).json()["set"]["top"] is None


def test_dragging_one_photo_teaches_only_about_that_photo(shoot, monkeypatch):  # noqa: F811
    _, _, client = shoot
    learned = []
    monkeypatch.setattr(fs, "learn_from_group", lambda *a: learned.append(a))
    data = _sort(client)
    _move(client, data, "IMG 3.jpg", good=True)
    _move(client, client.get("/api/cull/set").json()["set"], "IMG 3.jpg", good=False)
    assert learned == [(["IMG 3.jpg"], ["IMG 3.jpg"], ["IMG 3.jpg"], True), (["IMG 3.jpg"], ["IMG 3.jpg"], [], True)]


def test_top_needs_a_sorted_shoot(liked):
    _, _, client = liked
    client.post("/api/cull/set/suggest", json={"target": 2})
    assert client.post("/api/cull/set/top", json={"n": 1}).status_code == 409


def test_a_finished_set_from_before_stays_the_photos_to_use(shoot):  # noqa: F811
    _, _, client = shoot
    old = client.post("/api/cull/set/suggest", json={"target": 2, "pool": "all"}).json()["set"]
    used = _good(old)
    for g in old["groups"]:
        names = [f["filename"] for f in g["frames"]]
        client.post("/api/cull/set/choose", json={"frames": names, "chosen": [n for n in names if n in used]})
    data = _sort(client)
    assert set(data["ranked"][:data["top"]["n"]]) == used


def _sorted_state(photos=120):
    """Every photo is its own scene; the best third is good."""
    order = [f"p{i}" for i in range(photos)]
    good = set(order[:round(photos / 3)])
    return {"order": order, "groups": [
        {"frames": [n], "suggested": [n] * (n in good), "chosen": [n] * (n in good), "reviewed": n not in good}
        for n in sorted(order)
    ]}


def _check(state, liked):
    """Looks at the next scenes and likes the first few."""
    names = next_to_check(state)
    for i, name in enumerate(names):
        next(g for g in state["groups"] if name in g["frames"]).update(chosen=[name] * (i < liked), reviewed=True)
    shrink_if_few(state)
    return names


@pytest.mark.parametrize("liked, few", [(0, True), (7, True), (8, False)])
def test_few_liked_among_the_best_scenes_means_few_keepers(liked, few):
    state = _sorted_state(180)
    assert best_checked(state) == {"of": 20, "left": 20, "liked": 0, "few": False}
    assert _check(state, liked) == [f"p{i}" for i in range(20)]
    assert best_checked(state) == {"of": 20, "left": 0, "liked": liked, "few": few}
    # What was liked and a sixth of the other 160 photos, instead of the best third.
    assert len(chosen_names(state)) == liked + (27 if few else 40)


def test_an_unfinished_check_or_a_small_shoot_changes_nothing():
    state = _sorted_state()
    for name in next_to_check(state)[:19]:
        next(g for g in state["groups"] if name in g["frames"]).update(chosen=[], reviewed=True)
    shrink_if_few(state)
    assert best_checked(state)["left"] == 1 and len(chosen_names(state)) == 21
    assert next_to_check(state) == ["p19"]
    assert best_checked(_sorted_state(57)) is None and best_checked({"groups": []}) is None


def test_checking_more_goes_down_the_list_and_keeps_what_was_liked():
    state, liked = _sorted_state(), {"p0", "p1", "p2"}
    _check(state, 3)
    # Unchecked photos stay among the good ones, also in a small shoot.
    assert set(chosen_names(state)) == liked | {f"p{i}" for i in range(20, 37)}
    assert _check(state, 2) == [f"p{i}" for i in range(20, 40)]  # some had been taken out of the good ones
    liked |= {"p20", "p21"}
    assert set(chosen_names(state)) == liked | {f"p{i}" for i in range(40, 53)}
    assert _check(state, 1) == [f"p{i}" for i in range(40, 60)]  # some had never been good
    assert set(chosen_names(state)) == liked | {"p40"} | {f"p{i}" for i in range(60, 70)}


def test_scenes_are_counted_not_photos():
    order = [f"p{i}" for i in range(24)]  # 8 scenes of 3
    state = {"order": order, "groups": [
        {"frames": order[i::8], "suggested": [order[i]], "chosen": [order[i]], "reviewed": False} for i in range(8)]}
    assert best_checked(state) is None
    assert next_to_check(state) == order[:8]


def test_a_smaller_good_pile_keeps_changes_made_by_hand():
    state = _sorted_state()
    group = {g["frames"][0]: g for g in state["groups"]}
    group["p30"]["reviewed"] = True  # looked at and liked
    group["p99"].update(chosen=["p99"], reviewed=True)  # dragged up
    _check(state, 1)
    # Of the 98 photos neither checked nor changed, the best 16 are good.
    assert set(chosen_names(state)) == {"p0", "p30", "p99"} | {f"p{i}" for i in range(20, 37)}


def test_check_the_best_on_the_page(shoot, monkeypatch):  # noqa: F811
    _, _, client = shoot
    assert client.post("/api/cull/set/check").status_code == client.post("/api/cull/set/checked").status_code == 409
    monkeypatch.setattr(final_set, "BEST", 2)
    monkeypatch.setattr(final_set, "FEW", 0)
    monkeypatch.setattr(final_set, "GOOD_SHARE", 3 / 4)
    first = _sort(client)
    assert first["best"]["left"] == 2 and len(_good(first)) == 3
    data = client.post("/api/cull/set/check").json()
    assert len(data["check"]) == 2
    for name in data["check"]:
        _move(client, data["set"], name, good=False)
        data["set"] = client.get("/api/cull/set").json()["set"]
    done = client.post("/api/cull/set/checked").json()["set"]
    assert done["best"]["few"] and not _good(done)
    # Sorting again keeps the answer and the smaller pile; asking for more never repeats a scene.
    again = _sort(client)
    assert again["best"]["few"] and not _good(again)
    more = client.post("/api/cull/set/check").json()
    assert more["check"] and not set(more["check"]) & set(data["check"])
    assert _good(more["set"]) == set(more["check"])
