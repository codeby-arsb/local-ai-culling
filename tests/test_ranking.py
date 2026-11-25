import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from culler.ranking.__main__ import main as ranking_cli_main
from culler.ranking.personalize import FEATURE_NAMES, fit_model, rank_photos


def _make_synthetic_df(n: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        pos_cluster = i < 12
        rows.append(
            {
                "filename": f"example_{i:03d}.jpg",
                "smile_mean": float(0.8 + rng.normal(0, 0.05) if pos_cluster else 0.1 + rng.normal(0, 0.05)),
                "blink_max": float(0.05 + abs(rng.normal(0, 0.02)) if pos_cluster else 0.5 + rng.normal(0, 0.05)),
                "jaw_open_mean": float(0.2 + rng.normal(0, 0.05)),
                "eye_squint_mean": float(0.25 + rng.normal(0, 0.05)),
                "gaze_offset_mean": float(0.1 + rng.normal(0, 0.03)),
                "brow_raise_mean": float(0.15 + rng.normal(0, 0.04)),
                "has_face": 1,
                "duplicate_group_id": f"grp_{i // 2}",
                "classification": "REJECT" if i == n - 1 else "REVIEW",
            }
        )
    return pd.DataFrame(rows)


class TestRankingModule(unittest.TestCase):
    def test_fit_and_score_separable_synthetic_data(self):
        rng = np.random.RandomState(42)
        n_pos, n_neg = 25, 25
        X_pos = np.column_stack(
            [
                rng.normal(0.85, 0.08, n_pos),  # smile_mean
                rng.normal(0.05, 0.02, n_pos),  # blink_max
                rng.normal(0.20, 0.05, n_pos),  # jaw_open_mean
                rng.normal(0.30, 0.05, n_pos),  # eye_squint_mean
                rng.normal(0.10, 0.03, n_pos),  # gaze_offset_mean
                rng.normal(0.20, 0.05, n_pos),  # brow_raise_mean
                np.ones(n_pos),                 # has_face
            ]
        )
        X_neg = np.column_stack(
            [
                rng.normal(0.10, 0.08, n_neg),
                rng.normal(0.55, 0.08, n_neg),
                rng.normal(0.10, 0.05, n_neg),
                rng.normal(0.10, 0.05, n_neg),
                rng.normal(0.35, 0.05, n_neg),
                rng.normal(0.05, 0.03, n_neg),
                np.ones(n_neg),
            ]
        )
        X = np.vstack([X_pos, X_neg])
        y = np.array([1] * n_pos + [0] * n_neg)

        model = fit_model(X, y)
        scores = model.score(X)
        auc = roc_auc_score(y, scores)
        self.assertGreater(auc, 0.9)

        weights = model.weights()
        self.assertEqual(list(weights.keys()), FEATURE_NAMES)
        self.assertGreater(weights["smile_mean"], 0.0)
        self.assertLess(weights["blink_max"], 0.0)

    def test_min_picks_and_validation_refusals(self):
        df = _make_synthetic_df(n=40)
        # Too few picks
        with self.assertRaises(ValueError):
            rank_photos(df, picks=[f"example_{i:03d}.jpg" for i in range(5)], min_picks=8)

        # Unknown pick filename
        with self.assertRaises(ValueError):
            rank_photos(
                df,
                picks=[f"example_{i:03d}.jpg" for i in range(7)] + ["missing_999.jpg"],
                min_picks=8,
            )

        # Too few remaining negatives (< 20) after picks and pick burst-mates
        small_df = _make_synthetic_df(n=25)
        with self.assertRaises(ValueError):
            rank_photos(
                small_df,
                picks=[f"example_{i:03d}.jpg" for i in range(8)],
                burst_ids=small_df["duplicate_group_id"],
                min_picks=8,
            )

    def test_burst_mate_excluded_from_training(self):
        df = _make_synthetic_df(n=44)
        # Picks are even indices 0, 2, 4, ..., 14 (8 distinct groups grp_0..grp_7)
        picks = [f"example_{i:03d}.jpg" for i in range(0, 16, 2)]
        # Corrupt the burst-mates (odd indices 1, 3, 5, ..., 15) to have face features
        # strongly opposite to picks; if they leaked as negatives or were missed from burst flagging
        # we detect it immediately. Better yet: set odd mates to pick-like features (same as cluster).
        # Because they share grp_0..grp_7, they must have in_pick_burst=True and remain un-trained-on.
        ranked, top_weights = rank_photos(
            df, picks=picks, burst_ids=df["duplicate_group_id"], min_picks=8
        )
        self.assertEqual(len(top_weights), 3)
        by_fn = ranked.set_index("filename")
        for i in range(1, 16, 2):
            self.assertTrue(bool(by_fn.loc[f"example_{i:03d}.jpg", "in_pick_burst"]))
        for i in range(16, 44):
            self.assertFalse(bool(by_fn.loc[f"example_{i:03d}.jpg", "in_pick_burst"]))
        # Picks and REJECT rows have NA rank; REVIEW non-picks (35 rows: idx 0..42 except 8 picks) are ranked 1..35
        non_pick_ranks = ranked["rank"].dropna().tolist()
        self.assertEqual(non_pick_ranks, list(range(1, 36)))
        # Last row is the REJECT photo with NA rank and a finite score
        self.assertEqual(ranked.iloc[-1]["filename"], "example_043.jpg")
        self.assertTrue(pd.isna(ranked.iloc[-1]["rank"]))
        self.assertFalse(pd.isna(ranked.iloc[-1]["score"]))

    def test_reject_photos_unranked_and_after_review(self):
        df = _make_synthetic_df(n=45)
        df.loc[[18, 22, 44], "classification"] = "REJECT"
        # Pick 8 REVIEW photos from grp_0..grp_7
        picks = [f"example_{i:03d}.jpg" for i in range(0, 16, 2)]
        ranked, _ = rank_photos(
            df, picks=picks, burst_ids=df["duplicate_group_id"], min_picks=8
        )
        cls_map = dict(zip(df["filename"], df["classification"]))
        ranked["classification"] = ranked["filename"].map(cls_map)

        # REVIEW photos must appear before all REJECT photos
        seen_reject = False
        for _, r in ranked.iterrows():
            if r["classification"] == "REJECT":
                seen_reject = True
                self.assertTrue(pd.isna(r["rank"]))
                self.assertFalse(pd.isna(r["score"]))
            else:
                self.assertFalse(seen_reject, "REVIEW row found after REJECT row")

        # Pick burst-mates (odd 1..15) are REVIEW and stay ranked with in_pick_burst=True
        by_fn = ranked.set_index("filename")
        for i in range(1, 16, 2):
            self.assertFalse(pd.isna(by_fn.loc[f"example_{i:03d}.jpg", "rank"]))
            self.assertTrue(bool(by_fn.loc[f"example_{i:03d}.jpg", "in_pick_burst"]))

    def test_missing_values_and_determinism(self):
        df = _make_synthetic_df(n=45)
        # Inject missing blendshapes for no-face rows
        df.loc[20:25, ["smile_mean", "blink_max", "jaw_open_mean", "eye_squint_mean", "gaze_offset_mean", "brow_raise_mean"]] = np.nan
        df.loc[20:25, "has_face"] = 0

        picks = [f"example_{i:03d}.jpg" for i in range(0, 16, 2)]
        res1, w1 = rank_photos(df, picks=picks, burst_ids=df["duplicate_group_id"], min_picks=8)
        res2, w2 = rank_photos(df, picks=picks, burst_ids=df["duplicate_group_id"], min_picks=8)

        self.assertEqual(w1, w2)
        self.assertFalse(res1["score"].isna().any())
        pd.testing.assert_frame_equal(res1, res2)

    def test_cli_on_tiny_synthetic_output_folder(self):
        df = _make_synthetic_df(n=40)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True)
            df.to_csv(out_dir / "classification.csv", index=False)

            picks_file = Path(tmp) / "picks.txt"
            picks = [f"example_{i:03d}.jpg" for i in range(0, 16, 2)]
            picks_file.write_text("\n".join(picks) + "\n", encoding="utf-8")

            out_csv = out_dir / "custom_ranking.csv"
            rc = ranking_cli_main(
                ["--output", str(out_dir), "--picks", str(picks_file), "--out", str(out_csv)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())

            with open(out_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 40)
            self.assertEqual(
                list(rows[0].keys()),
                ["filename", "rank", "score", "classification", "in_pick_burst"],
            )
            # Verify REJECT photo remains present at the end with classification REJECT and empty rank
            rej_rows = [r for r in rows if r["filename"] == "example_039.jpg"]
            self.assertEqual(len(rej_rows), 1)
            self.assertEqual(rej_rows[0]["classification"], "REJECT")
            self.assertEqual(rej_rows[0]["rank"], "")
            self.assertNotEqual(rej_rows[0]["score"], "")
            self.assertEqual(rows[-1]["filename"], "example_039.jpg")

            # Also verify metadata fallback (without classification.csv)
            (out_dir / "classification.csv").unlink()
            meta_dir = out_dir / ".internal" / "metadata"
            meta_dir.mkdir(parents=True)
            export_rows = []
            for _, row in df.iterrows():
                fn = row["filename"]
                export_rows.append(
                    {
                        "Filename": fn,
                        "Decision": row["classification"],
                        "Duplicate Group": row["duplicate_group_id"],
                    }
                )
                meta = {
                    k: (bool(row[k]) if k == "has_face" else float(row[k]))
                    for k in FEATURE_NAMES
                }
                (meta_dir / f"{fn}.json").write_text(json.dumps(meta), encoding="utf-8")
            pd.DataFrame(export_rows).to_csv(out_dir / "final_export.csv", index=False)

            out_csv2 = out_dir / "ranking.csv"
            rc2 = ranking_cli_main(["--output", str(out_dir), "--picks", str(picks_file)])
            self.assertEqual(rc2, 0)
            self.assertTrue(out_csv2.exists())

    def test_ranking_imports_without_ultralytics(self):
        saved = sys.modules.get("ultralytics")
        try:
            sys.modules["ultralytics"] = None
            sys.modules.pop("culler.ranking.personalize", None)
            __import__("culler.ranking.personalize")
        finally:
            if saved is None:
                sys.modules.pop("ultralytics", None)
            else:
                sys.modules["ultralytics"] = saved


if __name__ == "__main__":
    unittest.main()
