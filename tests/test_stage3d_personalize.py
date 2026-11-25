import unittest

import pandas as pd

from scripts.stage3d_personalize import (
    FIXED_FEATURES,
    build_part_b_features,
    evaluate_closed_eyes_rules,
    find_k_keeps_burst_boundary,
)


class TestStage3dPersonalize(unittest.TestCase):
    def test_find_k_keeps_burst_boundary_never_splits_burst(self):
        # Keeps at index 0, 2 (burst b2 spans indices 2,3,4), 5
        df = pd.DataFrame({
            "duplicate_group_id": ["b1", "b1", "b2", "b2", "b2", "s1", "s2"],
            "is_keep": [1, 0, 1, 0, 0, 1, 0],
        })
        # K=2 keeps reaches cum=2 at index 2 (inside b2 [2,3,4]) -> must advance cut to 5!
        cut_k2 = find_k_keeps_burst_boundary(df, k=2)
        self.assertEqual(cut_k2, 5)
        self.assertGreaterEqual(int(df.iloc[:cut_k2]["is_keep"].sum()), 2)

        # K=1 reaches cum=1 at index 0 (inside b1 [0,1]) -> must advance cut to 2!
        cut_k1 = find_k_keeps_burst_boundary(df, k=1)
        self.assertEqual(cut_k1, 2)

    def test_evaluate_closed_eyes_rules(self):
        eval_df = pd.DataFrame([
            # p0: single face, Both Eyes Closed, smile < 0.4, keep=no -> triggers Rules 1, 2, 3, 4
            {"filename": "p0.jpg", "in_my_keeps": "no", "eye_state": "Both Eyes Closed", "face_count": 1, "pipeline_smile": 0.1},
            # p1: single face, Both Eyes Closed, smile >= 0.4, keep=yes -> triggers Rule 1 & Rule 4, NOT Rule 2/3
            {"filename": "p1.jpg", "in_my_keeps": "yes", "eye_state": "Both Eyes Closed", "face_count": 1, "pipeline_smile": 0.6},
            # p2: group photo (2 faces), Both Eyes Closed, smile < 0.4, keep=yes -> triggers Rule 1 & 2, NOT Rule 3
            {"filename": "p2.jpg", "in_my_keeps": "yes", "eye_state": "Both Eyes Closed", "face_count": 2, "pipeline_smile": 0.2},
            # p3: YuNet blink > 0.6 below threshold 0.7 -> should NOT trigger Rule 4 at threshold=0.7
            {"filename": "p3.jpg", "in_my_keeps": "yes", "eye_state": "Open", "face_count": 1, "pipeline_smile": 0.9},
        ])
        face_df = pd.DataFrame([
            {"filename": "p0.jpg", "yunet_score": 0.95, "mp_blink": 0.80},
            {"filename": "p1.jpg", "yunet_score": 0.90, "mp_blink": 0.72},
            {"filename": "p2.jpg", "yunet_score": 0.85, "mp_blink": 0.50},
            {"filename": "p3.jpg", "yunet_score": 0.62, "mp_blink": 0.90},  # filtered out by cutoff 0.7
        ])

        res = evaluate_closed_eyes_rules(eval_df, face_df, yunet_threshold=0.7)
        self.assertEqual(res["rule1"]["non_keeps"], ["p0.jpg"])
        self.assertEqual(res["rule1"]["keeps"], ["p1.jpg", "p2.jpg"])
        self.assertEqual(res["rule2"]["non_keeps"], ["p0.jpg"])
        self.assertEqual(res["rule2"]["keeps"], ["p2.jpg"])
        self.assertEqual(res["rule3"]["non_keeps"], ["p0.jpg"])
        self.assertEqual(res["rule3"]["keeps"], [])
        self.assertEqual(res["rule4"]["non_keeps"], ["p0.jpg"])
        self.assertEqual(res["rule4"]["keeps"], ["p1.jpg"])

    def test_build_part_b_features_fixed_columns_and_nans(self):
        eval_df = pd.DataFrame([
            {"filename": "a.jpg", "in_my_keeps": "yes", "duplicate_group_id": "g1", "subject_sharpness": 100.0, "mean_brightness": 120.0},
            {"filename": "b.jpg", "in_my_keeps": "no", "duplicate_group_id": "g2", "subject_sharpness": 50.0, "mean_brightness": 90.0},
        ])
        face_df = pd.DataFrame([
            {
                "photo_idx": 0, "yunet_score": 0.85, "mp_smile": 0.8, "mp_jaw_open": 0.2,
                "mp_eye_squint": 0.1, "mp_brow_raise": 0.0, "mp_brow_down": 0.0, "mp_mouth_frown": 0.0,
                "mp_gaze_offset": 0.1, "mp_head_yaw": -20.0, "mp_head_pitch": -10.0, "mp_blink": 0.1,
                "crop_siglip_smiling": 1.0, "crop_siglip_laughing": 0.5, "crop_siglip_looking_camera": 1.2,
                "crop_siglip_candid_person": 0.3, "crop_siglip_posed_person": 0.2,
                "crop_siglip_joyful_moment": 0.4, "crop_siglip_neutral": -1.0,
            },
            {
                "photo_idx": 0, "yunet_score": 0.80, "mp_smile": 0.4, "mp_jaw_open": 0.0,
                "mp_eye_squint": 0.1, "mp_brow_raise": 0.0, "mp_brow_down": 0.0, "mp_mouth_frown": 0.0,
                "mp_gaze_offset": 0.3, "mp_head_yaw": 20.0, "mp_head_pitch": 10.0, "mp_blink": 0.5,
                "crop_siglip_smiling": 0.0, "crop_siglip_laughing": 0.1, "crop_siglip_looking_camera": 0.8,
                "crop_siglip_candid_person": 0.1, "crop_siglip_posed_person": 0.0,
                "crop_siglip_joyful_moment": 0.2, "crop_siglip_neutral": -0.2,
            },
        ])
        raw_faces = [
            {"filename": "a.jpg", "faces": [{"score": 0.85, "area": 400.0, "height_pct": 12.0}, {"score": 0.80, "area": 300.0, "height_pct": 10.0}]},
            {"filename": "b.jpg", "faces": [{"score": 0.55, "area": 200.0, "height_pct": 8.0}]},  # below 0.7 -> no face
        ]
        feat_df = build_part_b_features(eval_df, face_df, raw_faces, score_threshold=0.7)
        for col in FIXED_FEATURES:
            self.assertIn(col, feat_df.columns)
        self.assertEqual(len(FIXED_FEATURES), 22)
        # Photo 0: 2 faces, abs(yaw) mean must be 20.0 (not 0.0!), blink max must be 0.5
        self.assertEqual(feat_df.loc[0, "num_faces"], 2)
        self.assertEqual(feat_df.loc[0, "has_face"], 1)
        self.assertAlmostEqual(feat_df.loc[0, "mp_abs_head_yaw_mean"], 20.0)
        self.assertAlmostEqual(feat_df.loc[0, "mp_blink_max"], 0.5)
        # Photo 1: 0 faces >= 0.7 -> face features must be NaN (never 0)
        self.assertEqual(feat_df.loc[1, "num_faces"], 0)
        self.assertEqual(feat_df.loc[1, "has_face"], 0)
        self.assertTrue(pd.isna(feat_df.loc[1, "largest_face_height_pct"]))
        self.assertTrue(pd.isna(feat_df.loc[1, "mp_smile_mean"]))


if __name__ == "__main__":
    unittest.main()
