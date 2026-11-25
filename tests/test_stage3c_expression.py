import unittest

import numpy as np
import pandas as pd

from scripts.stage3c_expression import (
    compute_blink_safety_check,
    compute_visibility_audit,
    compute_within_burst_pair_accuracy,
    evaluate_single_feature,
    is_candidate_pair,
    shuffle_keep_labels_across_bursts,
)


class TestStage3cExpression(unittest.TestCase):
    def test_within_burst_pair_accuracy(self):
        # Burst A: keep=10, non-keep=5 -> 1 win / 1 pair
        # Burst B: keep=5, non-keep1=5 (tie=0.5), non-keep2=8 (loss=0) -> 0.5 / 2 pairs
        # Burst C: standalone keep=99 -> 0 pairs (excluded)
        # Burst D: keep=NaN, non-keep=3 -> 0 pairs (NaN excluded)
        df = pd.DataFrame({
            "duplicate_group_id": ["A", "A", "B", "B", "B", "C", "D", "D"],
        })
        y_true = np.array([1, 0, 1, 0, 0, 1, 1, 0])
        values = np.array([10.0, 5.0, 5.0, 5.0, 8.0, 99.0, np.nan, 3.0])

        acc, n_pairs, per_burst = compute_within_burst_pair_accuracy(df, y_true, values)
        # Total pairs = 1 + 2 = 3; total wins = 1.0 + 0.5 = 1.5 -> acc = 0.5
        self.assertEqual(n_pairs, 3)
        self.assertAlmostEqual(acc, 0.5)
        self.assertEqual(len(per_burst), 2)

    def test_evaluate_single_feature_and_bootstrap(self):
        # 6 bursts of size 2 (1 keep, 1 non-keep each), keep higher than non-keep in 5/6
        df = pd.DataFrame({
            "duplicate_group_id": [f"g{i // 2}" for i in range(12)],
        })
        y_true = np.array([1, 0] * 6)
        values = np.array([
            0.9, 0.1,
            0.8, 0.2,
            0.7, 0.3,
            0.85, 0.4,
            0.75, 0.25,
            0.2, 0.6,  # 1 inverted burst
        ])

        res = evaluate_single_feature(df, y_true, values, n_bootstraps=100, seed=42)
        self.assertEqual(res["n_covered"], 12)
        self.assertEqual(res["n_keeps_covered"], 6)
        self.assertEqual(res["n_pairs"], 6)
        self.assertAlmostEqual(res["pair_acc"], 5.0 / 6.0)
        self.assertGreater(res["auc"], 0.75)
        self.assertTrue(res["auc_ci_lo"] <= res["auc"] <= res["auc_ci_hi"])
        self.assertTrue(res["pair_ci_lo"] <= res["pair_acc"] <= res["pair_ci_hi"])

    def test_is_candidate_pair(self):
        self.assertTrue(is_candidate_pair(0.60, 0.58))
        self.assertTrue(is_candidate_pair(0.40, 0.42))
        self.assertFalse(is_candidate_pair(0.70, 0.30))  # opposite directions
        self.assertFalse(is_candidate_pair(0.65, 0.57))  # one below 0.58
        self.assertFalse(is_candidate_pair(0.35, 0.43))  # one above 0.42
        self.assertFalse(is_candidate_pair(np.nan, 0.70))

    def test_shuffle_keep_labels_across_bursts(self):
        df = pd.DataFrame({
            "duplicate_group_id": ["s1", "s2", "s3", "b1", "b1", "b2", "b2"],
        })
        y_true = np.array([1, 0, 0, 1, 0, 0, 0])
        rng = np.random.RandomState(42)
        y_perm = shuffle_keep_labels_across_bursts(df, y_true, rng)
        self.assertEqual(int(np.sum(y_perm)), int(np.sum(y_true)))
        # Size-1 total keeps must still be 1; size-2 total keeps must still be 1
        self.assertEqual(int(np.sum(y_perm[:3])), 1)
        self.assertEqual(int(np.sum(y_perm[3:])), 1)

    def test_visibility_and_blink_safety_counts(self):
        photo_df = pd.DataFrame({
            "is_keep": [1, 1, 0, 0],
            "pipeline_face_count": [1, 0, 0, 1],
            "num_faces": [2, 1, 0, 1],
            "largest_face_height_pct": [15.0, 8.0, np.nan, 10.0],
        })
        face_df = pd.DataFrame({
            "photo_idx": [0, 0, 1, 3],
            "mp_blink": [0.1, 0.75, 0.2, 0.85],  # photo 0 (keep, 2 faces) and photo 3 (non-keep) have blink > 0.6
        })

        vis = compute_visibility_audit(photo_df)
        self.assertAlmostEqual(vis["keeps"]["pipeline_pct"], 50.0)
        self.assertAlmostEqual(vis["keeps"]["yunet_pct"], 100.0)
        self.assertAlmostEqual(vis["keeps"]["median_largest_height_pct"], 11.5)

        blink = compute_blink_safety_check(photo_df, face_df, blink_thresh=0.6)
        self.assertEqual(blink["photos_any_blink_gt_thresh"], 2)
        self.assertEqual(blink["keeps_any_blink_gt_thresh"], 1)
        self.assertEqual(blink["keeps_multi_face"], 1)


if __name__ == "__main__":
    unittest.main()
