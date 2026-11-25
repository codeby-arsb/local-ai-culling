import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eval_keeps import load_components_dataframe
from scripts.stage3e_validate import (
    compute_preview_sharpness_measures,
    make_fav_from_anywhere_split,
)


class TestStage3eValidate(unittest.TestCase):
    def test_load_components_errors_on_missing_profile_or_constant_sharpness(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)

            # 1) Missing profile files -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                load_components_dataframe(out_dir)

            # 2) Present profile files, constant subject_sharpness -> ValueError
            (out_dir / "profiling").mkdir()
            pd.DataFrame([
                {"filename": "a.jpg", "subject_sharpness": 50.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 0.5, "duplicate_group_id": "g1"},
                {"filename": "b.jpg", "subject_sharpness": 50.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 0.5, "duplicate_group_id": "g2"},
            ]).to_csv(out_dir / "profiling" / "manual_review.csv", index=False)
            pd.DataFrame([
                {"filename": "a.jpg", "classification": "REVIEW", "classification_score": 45.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g1"},
                {"filename": "b.jpg", "classification": "REVIEW", "classification_score": 45.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g2"},
            ]).to_csv(out_dir / "classification.csv", index=False)

            with self.assertRaises(ValueError):
                load_components_dataframe(out_dir)

    def test_preview_sharpness_measures_s1_to_s4(self):
        # Create 160x160 image: uniform flat center [40:120, 40:120], checkerboard in top strip [0:40, 0:160] (16/64 = 25% of 8x8 tiles)
        gray = np.zeros((160, 160), dtype=np.uint8)
        yy, xx = np.meshgrid(np.arange(160), np.arange(160), indexing="ij")
        top_mask = yy < 40
        gray[top_mask] = (((yy[top_mask] + xx[top_mask]) % 2) * 255).astype(np.uint8)

        # Largest face box covering [10, 10, 20, 20] inside checkerboard (scaled 0.5 from 320x320)
        s1, s2, s3, s4 = compute_preview_sharpness_measures(gray, largest_face_box=[20.0, 20.0, 40.0, 40.0], orig_w=320, orig_h=320)
        self.assertGreater(s4, s1)
        self.assertGreater(s2, s3)  # S3 (center) is completely flat -> 0.0!
        self.assertAlmostEqual(s3, 0.0)

        # Without face box -> S4 falls back to S2
        s1_nf, s2_nf, s3_nf, s4_nf = compute_preview_sharpness_measures(gray, largest_face_box=None)
        self.assertAlmostEqual(s4_nf, s2_nf)

    def test_make_fav_from_anywhere_split_excludes_burst_mates_and_never_splits_bursts(self):
        # 24 photos: bursts b0 [0,1,2] (contains keep at 0), b1 [3,4] (contains keep at 3), plus standalone keeps & non-keeps
        rows = [
            {"duplicate_group_id": "b0", "is_keep": 1},  # 0 (keep)
            {"duplicate_group_id": "b0", "is_keep": 0},  # 1 (mate of 0)
            {"duplicate_group_id": "b0", "is_keep": 0},  # 2 (mate of 0)
            {"duplicate_group_id": "b1", "is_keep": 1},  # 3 (keep)
            {"duplicate_group_id": "b1", "is_keep": 0},  # 4 (mate of 3)
        ]
        # Add 19 more photos with some bursts and several keeps
        for i in range(5, 24):
            gid = "b_eval" if i in (10, 11, 12) else f"s_{i}"
            is_k = 1 if i in (6, 8, 10, 15, 19, 22) else 0
            rows.append({"duplicate_group_id": gid, "is_keep": is_k})

        df = pd.DataFrame(rows)
        split = make_fav_from_anywhere_split(df, k=4, seed=7)
        self.assertIsNotNone(split)
        assert split is not None

        picks = set(int(x) for x in split["picks"])
        np_idx = set(int(x) for x in split["non_pick_indices"])
        self.assertEqual(len(picks), 4)
        # All picks must be keeps and disjoint from non_pick_indices
        for p in picks:
            self.assertEqual(df.iloc[p]["is_keep"], 1)
            self.assertNotIn(p, np_idx)

        # No photo in non_pick_indices may share duplicate_group_id with any pick
        pick_gids = {df.iloc[p]["duplicate_group_id"] for p in picks}
        for idx in np_idx:
            self.assertNotIn(df.iloc[idx]["duplicate_group_id"], pick_gids)

        # Verify 5 contiguous folds never split any burst among non_pick_indices
        np_df = df.iloc[split["non_pick_indices"]].reset_index(drop=True)
        bounds = split["fold_bounds"]
        self.assertEqual(len(bounds), 6)
        self.assertEqual(bounds[0], 0)
        self.assertEqual(bounds[-1], len(np_df))
        for gid in np_df["duplicate_group_id"].unique():
            g_pos = set(np_df.index[np_df["duplicate_group_id"] == gid].tolist())
            in_folds = [
                len(g_pos.intersection(set(range(bounds[f], bounds[f + 1]))))
                for f in range(5)
            ]
            # Burst must reside in exactly one fold
            self.assertEqual(sum(1 for c in in_folds if c > 0), 1)


if __name__ == "__main__":
    unittest.main()
