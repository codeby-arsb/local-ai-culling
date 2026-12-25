import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import culler.dashboard.feedback_server as fs
from culler.ranking.personalize import FEATURE_NAMES, rank_photos
from culler.taste.__main__ import main as taste_cli
from culler.taste.library import TasteLibrary, match_keeps


def _features(n: int, prefix: str, seed: int, smiling: int = 0) -> pd.DataFrame:
    """n photos; the first `smiling` ones smile a lot (the 'taste' to learn)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        smile = 0.8 + 0.1 * rng.random() if i < smiling else 0.1 * rng.random()
        rows.append({
            "filename": f"{prefix}_{i:03d}.jpg",
            "classification": "REVIEW",
            "duplicate_group_id": f"{prefix}_b{i}",
            "smile_mean": smile, "blink_max": rng.random() * 0.3, "jaw_open_mean": rng.random() * 0.2,
            "eye_squint_mean": rng.random() * 0.2, "gaze_offset_mean": rng.random() * 0.3,
            "brow_raise_mean": rng.random() * 0.2, "has_face": True,
        })
    return pd.DataFrame(rows)


class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.lib = TasteLibrary()

    def test_imported_shoot_gives_every_photo_a_label(self):
        df = _features(30, "a", 0, smiling=10)
        self.lib.add_shoot("s1", "Shoot A", df)
        self.assertEqual(self.lib.import_keeps("s1", df["filename"][:10]), 10)
        rows = self.lib.training_rows()
        self.assertEqual(len(rows), 30)
        self.assertEqual(int(rows["is_keep"].sum()), 10)
        self.assertEqual(list(rows.columns[: len(FEATURE_NAMES)]), FEATURE_NAMES)

    def test_unfinished_shoot_gives_only_explicit_decisions(self):
        df = _features(30, "a", 0)
        self.lib.add_shoot("s1", "Shoot A", df)
        self.lib.record_decisions("s1", {"a_000.jpg": "KEEP", "a_001.jpg": "REJECT",
                                         "a_002.jpg": "REVIEW", "a_003.jpg": "SKIPPED"})
        rows = self.lib.training_rows()
        self.assertEqual(sorted(rows["is_keep"].tolist()), [0, 1])

    def test_shoot_counts_as_finished_once_every_photo_is_decided(self):
        df = _features(3, "a", 0)
        self.lib.add_shoot("s1", "Shoot A", df)
        self.lib.record_decisions("s1", {"a_000.jpg": "KEEP", "a_001.jpg": "REVIEW", "a_002.jpg": "REJECT"})
        self.assertEqual(sorted(self.lib.training_rows()["is_keep"].tolist()), [0, 0, 1])

    def test_latest_decision_wins_and_rerun_keeps_decisions(self):
        df = _features(5, "a", 0)
        self.lib.add_shoot("s1", "Shoot A", df)
        self.lib.record_decisions("s1", {"a_000.jpg": "KEEP"})
        self.lib.record_decisions("s1", {"a_000.jpg": "REJECT"})
        self.lib.add_shoot("s1", "Shoot A", df)  # dashboard opened again
        rows = self.lib.training_rows()
        self.assertEqual(rows["is_keep"].tolist(), [0])

    def test_current_shoot_is_excluded_and_forget_removes(self):
        self.lib.add_shoot("s1", "A", _features(5, "a", 0))
        self.lib.import_keeps("s1", ["a_000.jpg"])
        self.lib.add_shoot("s2", "B", _features(5, "b", 1))
        self.lib.import_keeps("s2", ["b_000.jpg"])
        self.assertEqual(set(self.lib.training_rows(exclude_shoot="s2")["shoot_id"]), {"s1"})
        self.assertTrue(self.lib.forget_shoot("s1"))
        self.assertEqual(set(self.lib.training_rows()["shoot_id"]), {"s2"})

    def test_library_stores_no_paths(self):
        df = _features(5, "a", 0)
        df["original_path"] = "/home/someone/private/a.jpg"
        self.lib.add_shoot("s1", "A", df)
        self.assertNotIn(b"/home/someone", self.lib.path.read_bytes())

    def test_match_keeps_by_name_without_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            keeps = Path(tmp)
            (keeps / "sub").mkdir()
            (keeps / "DSC001.jpg").write_bytes(b"x")
            (keeps / "sub" / "dsc003.JPG").write_bytes(b"x")
            (keeps / "._DSC002.jpg").write_bytes(b"x")
            got = match_keeps(["DSC001.ARW", "DSC002.ARW", "DSC003.jpg"], keeps)
            self.assertEqual(got, ["DSC001.ARW", "DSC003.jpg"])


class TestRankingWithEarlierShoots(unittest.TestCase):
    def _background(self) -> pd.DataFrame:
        lib = TasteLibrary()
        df = _features(120, "old", 1, smiling=30)
        lib.add_shoot("old", "Old shoot", df)
        lib.import_keeps("old", df["filename"][:30])
        return lib.training_rows()

    def test_no_picks_needed_with_earlier_shoots(self):
        current = _features(60, "new", 2, smiling=15)
        ranked, weights = rank_photos(current, picks=[], background=self._background())
        top15 = set(ranked.sort_values("rank")["filename"].head(15))
        self.assertGreaterEqual(len(top15 & set(current["filename"][:15])), 13)
        self.assertIn("more smiling", weights[0])

    def test_without_earlier_shoots_eight_picks_still_required(self):
        current = _features(60, "new", 2, smiling=15)
        with self.assertRaises(ValueError):
            rank_photos(current, picks=list(current["filename"][:3]))
        too_small = self._background().head(10)
        with self.assertRaises(ValueError):
            rank_photos(current, picks=list(current["filename"][:3]), background=too_small)

    def test_picks_and_earlier_shoots_combine(self):
        current = _features(60, "new", 2, smiling=15)
        ranked, _ = rank_photos(current, picks=list(current["filename"][:3]), background=self._background())
        self.assertTrue(ranked["rank"].notna().sum() == 57)


class TestDashboardUsesLibrary(unittest.TestCase):
    def _output(self, tmp: Path, prefix: str, seed: int, dataset_id: str) -> Path:
        out = tmp / prefix
        (out / ".internal" / "metadata").mkdir(parents=True)
        df = _features(60, prefix, seed, smiling=15)
        rows = []
        for _, r in df.iterrows():
            meta = {k: r[k] for k in FEATURE_NAMES if k != "has_face"}
            meta["has_face"] = True
            (out / ".internal" / "metadata" / f"{r['filename']}.json").write_text(json.dumps(meta))
            rows.append({"Filename": r["filename"], "Decision": "REVIEW", "Duplicate Group": r["duplicate_group_id"]})
        pd.DataFrame(rows).to_csv(out / "final_export.csv", index=False)
        (out / "session.json").write_text(json.dumps({"dataset_id": dataset_id, "dataset_name": prefix}))
        return out

    def test_decisions_flow_into_library_and_rank_without_picks(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            old = self._output(tmp, "old", 1, "id-old")
            keeps = tmp / "old_keeps"
            keeps.mkdir()
            for i in range(15):
                (keeps / f"old_{i:03d}.jpg").write_bytes(b"x")
            # Not enough history yet: 15 keeps < 20
            self.assertEqual(taste_cli(["import", "--output", str(old), "--keeps", str(keeps)]), 0)

            new = self._output(tmp, "new", 2, "id-new")
            fs.manage_session(new)
            fs.sync_taste_library(new)
            prev = fs._OUTPUT_DIR
            fs._OUTPUT_DIR = str(new)
            try:
                client = TestClient(fs.app)
                r = client.post("/api/rank")
                self.assertEqual(r.status_code, 400)
                self.assertIn("python -m culler.taste import", r.json()["message"])

                for i in range(15, 20):
                    (keeps / f"old_{i:03d}.jpg").write_bytes(b"x")
                taste_cli(["import", "--output", str(old), "--keeps", str(keeps)])
                r = client.post("/api/rank")
                self.assertEqual(r.status_code, 200, r.text)
                body = r.json()
                self.assertEqual((body["pick_count"], body["library_shoots"], body["library_keeps"]), (0, 1, 20))

                client.post("/api/feedback", json={"filename": "new_000.jpg", "ai_classification": "REVIEW",
                                                   "photographer_decision": "KEEP"})
                rows = TasteLibrary().training_rows()
                self.assertIn("id-new", set(rows["shoot_id"]))
                self.assertEqual(client.post("/api/rank").json()["library_shoots"], 1)

                # From 8 picks on, this shoot's picks alone drive the ranking
                for i in range(1, 8):
                    client.post("/api/feedback", json={"filename": f"new_{i:03d}.jpg",
                                                       "ai_classification": "REVIEW",
                                                       "photographer_decision": "KEEP"})
                body = client.post("/api/rank").json()
                self.assertEqual((body["pick_count"], body["library_shoots"]), (8, 0))
            finally:
                fs._OUTPUT_DIR = prev

    def test_imported_keeps_win_over_older_dashboard_decisions(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            out = self._output(tmp, "s", 1, "id-s")
            fs.manage_session(out)
            fs.sync_taste_library(out)
            prev = fs._OUTPUT_DIR
            fs._OUTPUT_DIR = str(out)

            def kept():
                rows = TasteLibrary().training_rows()
                return set(rows.loc[rows["is_keep"] == 1, "filename"])

            try:
                fs.save_decisions([("s_000.jpg", "REVIEW", "REJECT"), ("s_001.jpg", "REVIEW", "KEEP")])
                fs.sync_taste_library(out)
                self.assertEqual(kept(), {"s_001.jpg"})

                keeps = tmp / "keeps"
                keeps.mkdir()
                (keeps / "s_000.jpg").write_bytes(b"x")
                taste_cli(["import", "--output", str(out), "--keeps", str(keeps)])
                fs.sync_taste_library(out)  # opening the dashboard again
                self.assertEqual(kept(), {"s_000.jpg"})

                # A choice made after the import counts, and survives reopening
                fs.save_decisions([("s_002.jpg", "REVIEW", "KEEP")])
                fs.sync_taste_library(out)
                self.assertEqual(kept(), {"s_000.jpg", "s_002.jpg"})
            finally:
                fs._OUTPUT_DIR = prev

    def test_switched_off_library_records_nothing(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as t:
            new = self._output(Path(t), "new", 2, "id-new")
            with mock.patch.object(fs.AppConfig, "get", side_effect=lambda k, d=None: False if k == "taste.enabled" else d):
                fs.sync_taste_library(new)
            self.assertIsNone(fs._SHOOT_ID)
            self.assertEqual(TasteLibrary().shoots(), [])


class TestLearningOnThePage(unittest.TestCase):
    """Checked picks and a folder of keeps both reach the taste library."""

    _output = TestDashboardUsesLibrary._output

    def setUp(self):
        super().setUp()
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.tmp = Path(self._dir.name)
        self.out = self._output(self.tmp, "s", 1, "id-s")
        export = pd.read_csv(self.out / "final_export.csv")
        export["Duplicate Group"] = [f"burst{i // 4}" for i in range(len(export))]
        export.to_csv(self.out / "final_export.csv", index=False)
        previous = fs._OUTPUT_DIR
        self.addCleanup(lambda: setattr(fs, "_OUTPUT_DIR", previous))
        fs.open_shoot(self.out)
        self.client = TestClient(fs.app)

    def _known(self):
        rows = TasteLibrary().training_rows()
        return dict(zip(rows["filename"], rows["is_keep"]))

    def _choose(self, group, chosen, reviewed=True):
        r = self.client.post("/api/cull/set/choose", json={
            "frames": [f["filename"] for f in group["frames"]], "chosen": chosen, "reviewed": reviewed})
        self.assertEqual(r.status_code, 200, r.text)

    def _group(self):
        data = self.client.post("/api/cull/set/suggest", json={"target": 5, "pool": "all"}).json()
        group = next(g for g in data["set"]["groups"]
                     if any(f["suggested"] for f in g["frames"]) and len(g["frames"]) > 2)
        pick = next(f["filename"] for f in group["frames"] if f["suggested"])
        return group, pick, [f["filename"] for f in group["frames"] if not f["suggested"]]

    def test_a_swap_is_learned_and_undone(self):
        group, pick, others = self._group()
        self.assertEqual(self._known(), {})  # the tool's own picks teach it nothing
        self._choose(group, [others[0]])
        self.assertEqual(self._known(), {others[0]: 1, pick: 0})  # other look-alikes are left out
        self._choose(group, [])
        self.assertEqual(self._known(), {pick: 0, **dict.fromkeys(others, 0)})
        self._choose(group, [pick], reviewed=False)
        self.assertEqual(self._known(), {})

    def test_adding_and_removing_a_photo_nobody_picked_says_nothing(self):
        data = self.client.post("/api/cull/set/suggest", json={"target": 2, "pool": "all"}).json()
        group = next(g for g in data["set"]["groups"] if not any(f["suggested"] for f in g["frames"]))
        added = group["frames"][0]["filename"]
        self._choose(group, [added])
        self.assertEqual(self._known(), {added: 1})
        self._choose(group, [])
        self.assertEqual(self._known(), {})

    def test_culling_by_hand_outranks_a_swap(self):
        group, pick, others = self._group()
        fs.save_decisions([(pick, "REVIEW", "KEEP")])
        self._choose(group, [others[0]])
        self.assertEqual(self._known(), {pick: 1, others[0]: 1})

    def test_teach_from_a_folder(self):
        keeps = self.tmp / "s_my_keeps"
        keeps.mkdir()
        teach = lambda p: self.client.post("/api/cull/teach", json={"path": str(p)})  # noqa: E731
        self.assertEqual(teach(keeps).status_code, 400)  # empty: must not mark everything as not kept
        self.assertEqual(self._known(), {})
        for i in range(12):
            (keeps / f"s_{i:03d}.png").write_bytes(b"x")
        r = teach(keeps)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual((d["photos"], d["kept"], d["picked"], d["shoots"]), (60, 12, 20, 1))
        self.assertLessEqual(d["agreed"], 12)
        self.assertEqual((len(self._known()), sum(self._known().values())), (60, 12))
        # What the folder says is not changed by later swaps
        group, pick, others = self._group()
        before = self._known()
        self._choose(group, [others[0]])
        self.assertEqual(self._known(), before)

    def test_a_renamed_folder_is_the_same_shoot(self):
        keeps = self.tmp / "keeps"
        keeps.mkdir()
        for i in range(12):
            (keeps / f"s_{i:03d}.jpg").write_bytes(b"x")
        self.assertEqual(self.client.post("/api/cull/teach", json={"path": str(keeps)}).status_code, 200)
        # The same photos from a renamed folder: another id, same names and faces
        (self.tmp / "again").mkdir()
        again = self._output(self.tmp / "again", "s", 1, "id-renamed")
        fs.open_shoot(again)
        self.assertEqual([s.shoot_id for s in TasteLibrary().shoots()], ["id-s"])
        self.assertEqual(sum(self._known().values()), 12)
        scores = fs.scores_from_earlier_shoots(again).values()
        self.assertTrue(all(np.isnan(v) for v in scores))  # nothing learned from itself

    def test_equal_file_names_are_not_enough(self):
        (self.tmp / "other").mkdir()
        fs.open_shoot(self._output(self.tmp / "other", "s", 7, "id-other"))
        self.assertEqual({s.shoot_id for s in TasteLibrary().shoots()}, {"id-s", "id-other"})
        self.assertEqual(fs._SAME_PHOTOS, {"id-other"})

    def test_a_duplicate_from_before_is_cleaned_up(self):
        df = _features(60, "s", 1, smiling=15)
        library = TasteLibrary()
        library.add_shoot("id-taught", "old name", df, source="import")
        library.import_keeps("id-taught", df["filename"][:10])
        library.record_decisions("id-s", {"s_020.jpg": "KEEP"})
        fs.open_shoot(self.out)
        self.assertEqual([s.shoot_id for s in library.shoots()], ["id-taught"])
        self.assertEqual(sum(self._known().values()), 10)

    def test_a_smaller_export_is_recognised_by_what_it_shows(self):
        rng = np.random.default_rng(0)
        df, resized = _features(30, "s", 1), _features(30, "s", 2)
        shown = {f: rng.normal(size=16) for f in df["filename"]}
        library = TasteLibrary()
        library.add_shoot("big", "big", df, source="import")
        library.add_vectors("big", "m", shown)
        nearly = {f: v + rng.normal(size=16) * 0.02 for f, v in shown.items()}
        self.assertIn("big", library.same_photos(resized, nearly))
        self.assertEqual(library.adopt("small", resized, nearly), "big")
        different = {f: rng.normal(size=16) for f in shown}
        self.assertEqual(library.adopt("small", resized, different), "small")
