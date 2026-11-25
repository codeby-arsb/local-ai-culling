import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.candidates import (
    compute_hard_fails,
    compute_hard_fails_m5,
    compute_local_medians,
    compute_local_percentiles,
    compute_whole_percentiles,
    evaluate_model_metrics,
    run_model_m0,
    run_model_m1,
    run_model_m2,
    run_model_m3,
    run_model_m4,
    run_model_m5,
    run_model_m5a,
    run_model_m5b,
    run_model_m5c,
)
from scripts.eval_keeps import (
    evaluate_dataset,
    find_burst_split_boundary,
    parse_dataset_spec,
    sort_chronologically,
)


class TestStage3Models(unittest.TestCase):
    def test_compute_local_percentiles_boundary_clamping(self):
        # 10 values, ascending
        values = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
        # Window +- 2: at index 0, window is [0:3] -> [10, 20, 30]
        # value 10 is 1st of 3 -> weak percentile is 1/3 * 100 = 33.33%
        pcts = compute_local_percentiles(values, window_before=2, window_after=2)
        self.assertEqual(len(pcts), 10)
        self.assertAlmostEqual(pcts[0], 100.0 / 3.0, places=2)
        # At index 9, window is [7:10] -> [80, 90, 100]
        # value 100 is 3rd of 3 -> 100.0%
        self.assertAlmostEqual(pcts[9], 100.0, places=2)

    def test_compute_whole_percentiles(self):
        values = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        pcts = compute_whole_percentiles(values)
        self.assertEqual(len(pcts), 5)
        self.assertAlmostEqual(pcts[0], 20.0)
        self.assertAlmostEqual(pcts[2], 60.0)
        self.assertAlmostEqual(pcts[4], 100.0)

    def test_compute_hard_fails(self):
        data = [
            # 0: normal image -> pass
            {"mean_brightness": 120.0, "eye_state": "Open", "face_count": 1},
            # 1: local sharpness < 5% -> hard fail
            {"mean_brightness": 120.0, "eye_state": "Open", "face_count": 1},
            # 2: too dark (< 12) -> hard fail
            {"mean_brightness": 10.0, "eye_state": "Open", "face_count": 1},
            # 3: too bright (> 245) -> hard fail
            {"mean_brightness": 248.0, "eye_state": "Open", "face_count": 1},
            # 4: both eyes closed with face -> hard fail
            {"mean_brightness": 120.0, "eye_state": "Both Eyes Closed", "face_count": 1},
            # 5: both eyes closed but NO face detected -> pass
            {"mean_brightness": 120.0, "eye_state": "Both Eyes Closed", "face_count": 0},
        ]
        df = pd.DataFrame(data)
        local_ss_pct = np.array([50.0, 3.5, 50.0, 50.0, 50.0, 50.0])

        hard_fails, reasons = compute_hard_fails(df, local_ss_pct)
        self.assertFalse(hard_fails[0])
        self.assertTrue(hard_fails[1])
        self.assertIn("Local Sharpness < 5%", reasons[1])
        self.assertTrue(hard_fails[2])
        self.assertIn("Extreme Brightness", reasons[2])
        self.assertTrue(hard_fails[3])
        self.assertIn("Extreme Brightness", reasons[3])
        self.assertTrue(hard_fails[4])
        self.assertIn("Both Eyes Closed with Face", reasons[4])
        self.assertFalse(hard_fails[5])

    def test_candidate_models_m0_to_m4(self):
        # 4 photos
        data = [
            {
                "filename": "img_1.jpg",
                "subject_sharpness": 120.0,
                "term_ss": 36.0,
                "term_sv": 25.0,
                "term_fc": 10.0,
                "term_fs": 5.0,
                "penalty_noise": 2.0,
                "penalty_ue": 8.0,
                "penalty_expr": 0.0,
                "penalty_edit": 15.0,
                "is_best_frame": "Yes",
                "mean_brightness": 100.0,
                "eye_state": "Open",
                "face_count": 1,
            },
            {
                "filename": "img_2.jpg",
                "subject_sharpness": 80.0,
                "term_ss": 24.0,
                "term_sv": 20.0,
                "term_fc": 0.0,
                "term_fs": 0.0,
                "penalty_noise": 0.0,
                "penalty_ue": 0.0,
                "penalty_expr": 0.0,
                "penalty_edit": 2.0,
                "is_best_frame": "No",
                "mean_brightness": 110.0,
                "eye_state": "Open",
                "face_count": 0,
            },
            {
                "filename": "img_3.jpg",
                "subject_sharpness": 20.0,
                "term_ss": 6.0,
                "term_sv": 10.0,
                "term_fc": 0.0,
                "term_fs": 0.0,
                "penalty_noise": 0.0,
                "penalty_ue": 0.0,
                "penalty_expr": 0.0,
                "penalty_edit": 0.0,
                "is_best_frame": "Yes",
                "mean_brightness": 8.0,  # Extreme dark -> hard fail
                "eye_state": "Open",
                "face_count": 0,
            },
            {
                "filename": "img_4.jpg",
                "subject_sharpness": 5.0,  # ss < 10 -> REJECT on M0
                "term_ss": 1.5,
                "term_sv": 5.0,
                "term_fc": 0.0,
                "term_fs": 0.0,
                "penalty_noise": 0.0,
                "penalty_ue": 0.0,
                "penalty_expr": 0.0,
                "penalty_edit": 0.0,
                "is_best_frame": "Yes",
                "mean_brightness": 100.0,
                "eye_state": "Open",
                "face_count": 0,
            },
        ]
        df = pd.DataFrame(data)

        # M0
        s0, c0 = run_model_m0(df)
        # img_1: 36+25+10+5 - 2 - 8 - 15 = 51.0 -> REVIEW (score < 60)
        self.assertAlmostEqual(s0[0], 51.0)
        self.assertEqual(c0[0], "REVIEW")
        # img_4: ss < 10 -> REJECT
        self.assertEqual(c0[3], "REJECT")

        # M1: pen_ue=0, pen_edit capped at 5.0
        s1, c1 = run_model_m1(df)
        # img_1: 36+25+10+5 - 2 - 0 - 5 = 69.0 -> KEEP (>=60, ss>30, is_best=Yes)
        self.assertAlmostEqual(s1[0], 69.0)
        self.assertEqual(c1[0], "KEEP")

        # Setup percentiles and hard fails for M2, M3, M4
        raw_ss = df["subject_sharpness"].values
        local_ss_pct = compute_local_percentiles(raw_ss, 2, 2)
        whole_ss_pct = compute_whole_percentiles(raw_ss)
        hard_fails, _ = compute_hard_fails(df, local_ss_pct)

        # img_3 is hard fail due to brightness 8.0
        self.assertTrue(hard_fails[2])

        # M2
        s2, c2 = run_model_m2(df, local_ss_pct, hard_fails)
        self.assertEqual(c2[2], "REJECT")  # hard fail
        # img_1 has highest score -> KEEP
        self.assertEqual(c2[0], "KEEP")

        # M3
        s3, c3 = run_model_m3(df, whole_ss_pct, hard_fails)
        self.assertEqual(c3[2], "REJECT")
        self.assertEqual(c3[0], "KEEP")

        # M4
        s4, c4 = run_model_m4(df, local_ss_pct, hard_fails)
        self.assertEqual(c4[2], "REJECT")
        self.assertEqual(c4[0], "KEEP")

    def test_evaluate_model_metrics(self):
        data = [
            {"in_my_keeps": "yes", "score": 90.0, "class": "KEEP", "duplicate_group_id": "b1"},
            {"in_my_keeps": "no", "score": 85.0, "class": "KEEP", "duplicate_group_id": "b1"},
            {"in_my_keeps": "yes", "score": 70.0, "class": "REVIEW", "duplicate_group_id": "b2"},
            {"in_my_keeps": "no", "score": 60.0, "class": "REVIEW", "duplicate_group_id": "b2"},
            {"in_my_keeps": "no", "score": 30.0, "class": "REJECT", "duplicate_group_id": "b3"},
        ]
        df = pd.DataFrame(data)
        metrics = evaluate_model_metrics(df, "score", "class")

        self.assertEqual(metrics["n_total"], 5)
        self.assertEqual(metrics["n_keeps"], 2)
        self.assertEqual(metrics["keeps_in_rej"], 0)
        self.assertAlmostEqual(metrics["keeps_in_rej_pct"], 0.0)
        self.assertEqual(metrics["tool_keep"], 2)
        self.assertEqual(metrics["k_in_keep"], 1)
        self.assertAlmostEqual(metrics["keep_precision"], 50.0)
        self.assertEqual(metrics["tool_rev"], 2)
        self.assertEqual(metrics["tool_rej"], 1)

        # Recall at top 30% (30% of 5 = 2 photos: scores 90 and 85)
        # Keeps in top 2 photos: 1 keep (score 90) -> 1/2 = 50.0%
        self.assertAlmostEqual(metrics["recall_top30"], 50.0)

        # Burst pick agreement
        # Burst b1 has 1 keep, size 2. Model pick is score 90 (which is a keep) -> match!
        # Burst b2 has 1 keep, size 2. Model pick is score 70 (which is a keep) -> match!
        # Both bursts matched -> 100.0% agreement
        self.assertEqual(metrics["burst_matches"], 2)
        self.assertEqual(metrics["burst_count_with_keeps"], 2)
        self.assertAlmostEqual(metrics["burst_agreement_pct"], 100.0)
        # Random expected probability: (1/2) + (1/2) = 1.0 -> 1.0 / 2 = 50.0%
        self.assertAlmostEqual(metrics["burst_random_pct"], 50.0)

    def test_find_burst_split_boundary_70_percent(self):
        # 10 photos: photos 6, 7, 8 are in burst 'burst_x'
        # Target 70% of 10 is index 7 (photo 7, inside burst_x)
        # Boundary must not split burst_x -> split before (index 5) or after (index 8)
        data = [
            {"photo_num": 1, "filename": "f1.jpg", "duplicate_group_id": "g1"},
            {"photo_num": 2, "filename": "f2.jpg", "duplicate_group_id": "g2"},
            {"photo_num": 3, "filename": "f3.jpg", "duplicate_group_id": "g3"},
            {"photo_num": 4, "filename": "f4.jpg", "duplicate_group_id": "g4"},
            {"photo_num": 5, "filename": "f5.jpg", "duplicate_group_id": "g5"},
            {"photo_num": 6, "filename": "f6.jpg", "duplicate_group_id": "burst_x"},
            {"photo_num": 7, "filename": "f7.jpg", "duplicate_group_id": "burst_x"},
            {"photo_num": 8, "filename": "f8.jpg", "duplicate_group_id": "burst_x"},
            {"photo_num": 9, "filename": "f9.jpg", "duplicate_group_id": "g6"},
            {"photo_num": 10, "filename": "f10.jpg", "duplicate_group_id": "g7"},
        ]
        df = pd.DataFrame(data)
        split_idx, desc = find_burst_split_boundary(df, target_photo_num=None, target_ratio=0.70)
        self.assertIn(split_idx, [5, 8])

        # Verify burst_x is undivided
        tuning = df.iloc[:split_idx]
        holdout = df.iloc[split_idx:]
        bx_tune = (tuning["duplicate_group_id"] == "burst_x").sum()
        bx_hold = (holdout["duplicate_group_id"] == "burst_x").sum()
        self.assertTrue(bx_tune == 0 or bx_tune == 3)
        self.assertTrue(bx_hold == 0 or bx_hold == 3)

    def test_parse_dataset_spec(self):
        name, out_p, keeps_p = parse_dataset_spec("SAM:/tmp/output:/tmp/keeps")
        self.assertEqual(name, "SAM")
        self.assertEqual(out_p, Path("/tmp/output"))
        self.assertEqual(keeps_p, Path("/tmp/keeps"))

        with self.assertRaises(ValueError):
            parse_dataset_spec("INVALID_SPEC_WITHOUT_COLONS")

    def test_sort_chronologically(self):
        data = [
            {"filename": "ARSB Sam (40 of 237).jpg", "capture_time": "2026-08-20 12:05:00"},
            {"filename": "ARSB Sam (10 of 237).jpg", "capture_time": "2026-08-20 12:01:00"},
            {"filename": "ARSB Sam (25 of 237).jpg", "capture_time": "2026-08-20 12:03:00"},
        ]
        df = pd.DataFrame(data)
        df_sorted = sort_chronologically(df)
        self.assertEqual(df_sorted.iloc[0]["filename"], "ARSB Sam (10 of 237).jpg")
        self.assertEqual(df_sorted.iloc[1]["filename"], "ARSB Sam (25 of 237).jpg")
        self.assertEqual(df_sorted.iloc[2]["filename"], "ARSB Sam (40 of 237).jpg")

    def test_evaluate_dataset_candidates_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            out_dir = tmp_path / "out"
            keeps_dir = tmp_path / "keeps"
            out_dir.mkdir()
            keeps_dir.mkdir()

            (keeps_dir / "img_1.jpg").touch()

            df_comp = pd.DataFrame([
                {
                    "filename": "img_1.jpg",
                    "subject_sharpness": 100.0,
                    "term_ss": 30.0,
                    "term_sv": 20.0,
                    "term_fc": 10.0,
                    "term_fs": 5.0,
                    "penalty_noise": 0.0,
                    "penalty_ue": 0.0,
                    "penalty_expr": 0.0,
                    "penalty_edit": 0.0,
                    "final_score": 65.0,
                    "classification": "KEEP",
                    "is_best_frame": "Yes",
                    "mean_brightness": 120.0,
                    "eye_state": "Open",
                    "face_count": 1,
                    "duplicate_group_id": "g1",
                },
                {
                    "filename": "img_2.jpg",
                    "subject_sharpness": 50.0,
                    "term_ss": 15.0,
                    "term_sv": 10.0,
                    "term_fc": 0.0,
                    "term_fs": 0.0,
                    "penalty_noise": 0.0,
                    "penalty_ue": 0.0,
                    "penalty_expr": 0.0,
                    "penalty_edit": 0.0,
                    "final_score": 25.0,
                    "classification": "REVIEW",
                    "is_best_frame": "Yes",
                    "mean_brightness": 120.0,
                    "eye_state": "Open",
                    "face_count": 0,
                    "duplicate_group_id": "g2",
                },
            ])
            df_comp.to_csv(out_dir / "eval_components.csv", index=False)

            df_exp, cand_metrics, _ = evaluate_dataset(
                output_dir=out_dir,
                keeps_dir=keeps_dir,
                run_candidates=True,
            )

            self.assertIn("m0_score", df_exp.columns)
            self.assertIn("m4_score", df_exp.columns)
            self.assertIn("m5b_score", df_exp.columns)
            self.assertIn("Whole Set", cand_metrics)
            self.assertIn("M0", cand_metrics["Whole Set"])
            self.assertIn("M4", cand_metrics["Whole Set"])
            self.assertIn("M5b", cand_metrics["Whole Set"])

    def test_compute_local_medians(self):
        values = np.array([10.0, 20.0, 30.0, 40.0, 50.0, np.nan, 70.0])
        meds = compute_local_medians(values, window_before=1, window_after=1)
        # At index 1: window [10, 20, 30] -> median 20
        self.assertAlmostEqual(meds[1], 20.0)
        # At index 4: window [40, 50, nan] -> valid [40, 50] -> median 45
        self.assertAlmostEqual(meds[4], 45.0)

    def test_compute_hard_fails_m5(self):
        data = [
            {"subject_sharpness": 15.0, "mean_brightness": 100.0, "eye_state": "Open", "face_count": 1},
            {"subject_sharpness": 80.0, "mean_brightness": 100.0, "eye_state": "Open", "face_count": 1},
            {"subject_sharpness": np.nan, "mean_brightness": 100.0, "eye_state": "Open", "face_count": 1},
            {"subject_sharpness": 50.0, "mean_brightness": 8.0, "eye_state": "Open", "face_count": 0},
            {"subject_sharpness": 50.0, "mean_brightness": 100.0, "eye_state": "Both Eyes Closed", "face_count": 1},
        ]
        df = pd.DataFrame(data)
        local_meds = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        # R = 0.30 -> threshold 30.0
        hard_fails, reasons = compute_hard_fails_m5(df, local_meds, r=0.30)
        # 0: 15 < 30 -> hard fail
        self.assertTrue(hard_fails[0])
        self.assertIn("Subject Sharpness < 0.30*Median", reasons[0])
        # 1: 80 >= 30 -> pass
        self.assertFalse(hard_fails[1])
        # 2: nan -> skip sharpness rule -> pass
        self.assertFalse(hard_fails[2])
        # 3: br < 12 -> hard fail
        self.assertTrue(hard_fails[3])
        # 4: eyes closed with face -> hard fail
        self.assertTrue(hard_fails[4])

    def test_run_model_m5_variants(self):
        data = [
            {
                "filename": "f1.jpg",
                "subject_sharpness": 25.0,  # 25 < 0.30*100 (hard fail on M5b) but 25 >= 0.20*100 (pass on M5a)
                "term_ss": 7.5,
                "term_sv": 20.0,
                "term_fc": 10.0,
                "term_fs": 5.0,
                "penalty_noise": 0.0,
                "penalty_ue": 0.0,
                "penalty_expr": 0.0,
                "penalty_edit": 0.0,
                "is_best_frame": "Yes",
                "mean_brightness": 120.0,
                "eye_state": "Open",
                "face_count": 1,
            },
            {
                "filename": "f2.jpg",
                "subject_sharpness": 100.0,
                "term_ss": 30.0,
                "term_sv": 20.0,
                "term_fc": 10.0,
                "term_fs": 5.0,
                "penalty_noise": 0.0,
                "penalty_ue": 0.0,
                "penalty_expr": 0.0,
                "penalty_edit": 0.0,
                "is_best_frame": "Yes",
                "mean_brightness": 120.0,
                "eye_state": "Open",
                "face_count": 1,
            },
        ]
        df = pd.DataFrame(data)
        # For M5a (R=0.20): local median of [25, 100] is 62.5. 0.20 * 62.5 = 12.5. 25 > 12.5 -> not hard fail
        _, c5a = run_model_m5a(df)
        self.assertNotEqual(c5a[0], "REJECT")

        # Test generic run_model_m5
        _, c5_custom = run_model_m5(df, r=0.20)
        self.assertEqual(c5a, c5_custom)

        # For M5c (R=0.40): 0.40 * 62.5 = 25.0. 25.0 is not strictly < 25.0.
        # But if raw_ss = 10:
        df.loc[0, "subject_sharpness"] = 10.0
        # local median is (10+100)/2 = 55. 0.30*55 = 16.5. 10 < 16.5 -> REJECT on M5b
        _, c5b = run_model_m5b(df)
        self.assertEqual(c5b[0], "REJECT")

        # 10 < 0.40*55 = 22 -> REJECT on M5c
        _, c5c = run_model_m5c(df)
        self.assertEqual(c5c[0], "REJECT")

    def test_parse_dataset_spec_with_spaces_and_quotes(self):
        spec = '  "ATTIRE" : "/tmp/output attire show" : "test_datasets/Attire Show_my_keeps"  '
        name, out_p, keeps_p = parse_dataset_spec(spec)
        self.assertEqual(name, "ATTIRE")
        self.assertEqual(out_p, Path("/tmp/output attire show"))
        self.assertEqual(keeps_p, Path("test_datasets/Attire Show_my_keeps"))


if __name__ == "__main__":
    unittest.main()
