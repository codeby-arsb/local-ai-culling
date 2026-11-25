import tempfile
import unittest
from pathlib import Path
import pandas as pd

from scripts.eval_keeps import (
    evaluate_dataset,
    find_burst_split_boundary,
    parse_overrides,
    recompute_scores_and_classification,
)


class TestEvalKeepsHarness(unittest.TestCase):
    def test_parse_overrides(self):
        # Single override
        ov1 = parse_overrides(["underexposure_penalty=0"])
        self.assertEqual(ov1.get("underexposure_penalty"), 0.0)

        # Multiple comma-separated and aliases
        ov2 = parse_overrides(["ue=0,cap_edit=5,keep_thresh=55,reject_thresh=30"])
        self.assertEqual(ov2.get("underexposure_penalty"), 0.0)
        self.assertEqual(ov2.get("cap_editability_penalty"), 5.0)
        self.assertEqual(ov2.get("keep_threshold"), 55.0)
        self.assertEqual(ov2.get("reject_threshold"), 30.0)

        # Invalid override
        with self.assertRaises(ValueError):
            parse_overrides(["malformed_override"])

    def test_burst_split_boundary_never_splits_burst(self):
        # Create 10 fake photos with a 4-shot burst spanning photos 4, 5, 6, 7
        data = [
            {"photo_num": 1, "filename": "img_1.jpg", "duplicate_group_id": "g1"},
            {"photo_num": 2, "filename": "img_2.jpg", "duplicate_group_id": "g2"},
            {"photo_num": 3, "filename": "img_3.jpg", "duplicate_group_id": "g3"},
            {"photo_num": 4, "filename": "img_4.jpg", "duplicate_group_id": "burst_a"},
            {"photo_num": 5, "filename": "img_5.jpg", "duplicate_group_id": "burst_a"},
            {"photo_num": 6, "filename": "img_6.jpg", "duplicate_group_id": "burst_a"},
            {"photo_num": 7, "filename": "img_7.jpg", "duplicate_group_id": "burst_a"},
            {"photo_num": 8, "filename": "img_8.jpg", "duplicate_group_id": "g4"},
            {"photo_num": 9, "filename": "img_9.jpg", "duplicate_group_id": "g5"},
            {"photo_num": 10, "filename": "img_10.jpg", "duplicate_group_id": "g6"},
        ]
        df = pd.DataFrame(data)

        # Target photo 5 is inside burst_a (photos 4-7). Split must be at 3 (before burst) or 7 (after burst).
        split_idx, desc = find_burst_split_boundary(df, target_photo_num=5)
        # Distance to 5 from 3 is 2; distance to 5 from 7 is 2. Either 3 or 7 is valid; neither splits burst_a.
        self.assertIn(split_idx, [3, 7])

        # Verify burst_a is completely in one set
        tuning = df.iloc[:split_idx]
        holdout = df.iloc[split_idx:]
        burst_a_in_tuning = (tuning["duplicate_group_id"] == "burst_a").sum()
        burst_a_in_holdout = (holdout["duplicate_group_id"] == "burst_a").sum()
        self.assertTrue(burst_a_in_tuning == 0 or burst_a_in_tuning == 4)
        self.assertTrue(burst_a_in_holdout == 0 or burst_a_in_holdout == 4)

    def test_recompute_scores_and_classification(self):
        # Image that was REJECT due to heavy editability penalty
        data = [{
            "filename": "test_1.jpg",
            "term_ss": 45.0,
            "term_sv": 25.0,
            "term_fc": 0.0,
            "term_fs": 0.0,
            "penalty_noise": 5.0,
            "penalty_ue": 5.0,
            "penalty_expr": 0.0,
            "penalty_edit": 25.0,  # 70 - 35 = 35 -> REJECT (<40)
            "subject_sharpness": 80.0,
            "is_best_frame": "Yes",
        }]
        df = pd.DataFrame(data)

        # Baseline
        df_base = recompute_scores_and_classification(df, {})
        self.assertEqual(df_base.iloc[0]["classification"], "REJECT")
        self.assertAlmostEqual(df_base.iloc[0]["classification_score"], 35.0)

        # Override: remove editability penalty
        df_no_edit = recompute_scores_and_classification(df, {"editability_penalty": 0.0})
        # Score becomes 45 + 25 - 5 - 5 = 60 -> KEEP (>=60 and SS > 30 and is_best)
        self.assertEqual(df_no_edit.iloc[0]["classification"], "KEEP")
        self.assertAlmostEqual(df_no_edit.iloc[0]["classification_score"], 60.0)

    def test_evaluate_dataset_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_dir = tmp_path / "pipeline_output"
            keeps_dir = tmp_path / "keeps"
            out_dir.mkdir()
            keeps_dir.mkdir()

            # Create fake keeps (2 photos)
            (keeps_dir / "img_1.jpg").touch()
            (keeps_dir / "img_3.jpg").touch()

            # Create fake profile files (4 photos)
            (out_dir / "profiling").mkdir(parents=True, exist_ok=True)
            df_manual = pd.DataFrame([
                {"filename": "img_1.jpg", "subject_sharpness": 100.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 1.0, "duplicate_group_id": "g1"},
                {"filename": "img_2.jpg", "subject_sharpness": 60.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 0.9, "duplicate_group_id": "g2"},
                {"filename": "img_3.jpg", "subject_sharpness": 40.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 0.5, "duplicate_group_id": "g3"},
                {"filename": "img_4.jpg", "subject_sharpness": 20.0, "face_sharpness": 0.0, "luminance_noise": 0.0, "subject_visibility_score": 0.2, "duplicate_group_id": "g4"},
            ])
            df_manual.to_csv(out_dir / "profiling" / "manual_review.csv", index=False)
            df_class = pd.DataFrame([
                {"filename": "img_1.jpg", "classification": "KEEP", "classification_score": 60.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g1", "number_of_faces": 1},
                {"filename": "img_2.jpg", "classification": "REVIEW", "classification_score": 45.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g2", "number_of_faces": 0},
                {"filename": "img_3.jpg", "classification": "REJECT", "classification_score": 27.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g3", "number_of_faces": 0},
                {"filename": "img_4.jpg", "classification": "REJECT", "classification_score": 12.0, "editability_score": 85.0, "is_best_frame": True, "duplicate_group_id": "g4", "number_of_faces": 0},
            ])
            df_class.to_csv(out_dir / "classification.csv", index=False)

            csv_out = tmp_path / "per_photo.csv"
            df_exp, metrics, split_desc = evaluate_dataset(
                output_dir=out_dir,
                keeps_dir=keeps_dir,
                csv_output_path=csv_out,
                target_photo_num=2,
            )

            # Check CSV output
            self.assertTrue(csv_out.exists())
            self.assertEqual(len(df_exp), 4)
            self.assertIn("in_my_keeps", df_exp.columns)
            self.assertIn("subject_sharpness", df_exp.columns)

            # Check metrics
            whole = metrics["whole"]
            self.assertEqual(whole["total"], 4)
            self.assertEqual(whole["n_keeps"], 2)
            self.assertEqual(whole["n_non_keeps"], 2)
            self.assertEqual(whole["keeps_in_keep"], 1)
            self.assertEqual(whole["keeps_in_rej"], 1)
            self.assertEqual(whole["non_keeps_in_rev"], 1)
            self.assertEqual(whole["non_keeps_in_rej"], 1)
            self.assertAlmostEqual(whole["keep_precision"], 100.0)


if __name__ == "__main__":
    unittest.main()
