import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.lockbox_exam import (
    REPO_ROOT,
    _parse_k_values,
    build_rejects_contact_sheets,
    compute_sharpness_baseline_q,
    evaluate_criteria,
    evaluate_ranking_section,
    format_criteria_lines,
    match_keeps,
    validate_repo_and_workdir,
)


def _touch_dummy(dir_path: Path, filenames) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    for fn in filenames:
        (dir_path / fn).write_bytes(b"fake")


class TestLockboxExam(unittest.TestCase):
    def test_refuses_workdir_inside_git_repo(self):
        inside = REPO_ROOT / "tmp_exam_inside"
        with self.assertRaises(ValueError):
            validate_repo_and_workdir(inside, repo_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            validate_repo_and_workdir(REPO_ROOT, repo_root=REPO_ROOT)
        with self.assertRaises(ValueError):
            validate_repo_and_workdir(inside, repo_root=REPO_ROOT, allow_dirty=True)
        with tempfile.TemporaryDirectory() as out_tmp:
            res = validate_repo_and_workdir(Path(out_tmp), repo_root=REPO_ROOT, allow_dirty=True)
            self.assertTrue(len(res) >= 40)

    def test_keep_matching_exact_case_diff_and_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            photos = Path(tmp) / "photos"
            keeps = Path(tmp) / "keeps"
            _touch_dummy(photos, [f"example_{i:03d}.jpg" for i in range(1, 21)])
            _touch_dummy(keeps, [f"example_{i:03d}.jpg" for i in range(1, 13)])

            res = match_keeps(photos, keeps)
            self.assertEqual(res["photo_count"], 20)
            self.assertEqual(res["keep_count"], 12)
            self.assertAlmostEqual(res["keep_rate"], 0.6)

            # < 12 keeps must abort
            keeps_small = Path(tmp) / "keeps_small"
            _touch_dummy(keeps_small, [f"example_{i:03d}.jpg" for i in range(1, 10)])
            with self.assertRaises(ValueError):
                match_keeps(photos, keeps_small)

            # Case-only difference must report and abort when ignore_case=False
            keeps_case = Path(tmp) / "keeps_case"
            _touch_dummy(
                keeps_case,
                [f"example_{i:03d}.jpg" for i in range(1, 11)]
                + ["EXAMPLE_011.JPG", "example_012.JPG", "example_001.xmp"],
            )
            with self.assertRaises(ValueError) as ctx:
                match_keeps(photos, keeps_case, ignore_case=False)
            self.assertIn("case-only", str(ctx.exception).lower())

            # With ignore_case=True: resolves stem & extension case one-to-one and logs .xmp ignored
            res_ci = match_keeps(photos, keeps_case, ignore_case=True)
            self.assertEqual(res_ci["keep_count"], 12)
            self.assertEqual(res_ci["case_changed_count"], 2)
            self.assertEqual(res_ci["ignored_extensions"], {".xmp": 1})
            self.assertIn("example_011.jpg", res_ci["keep_names"])
            self.assertIn("example_012.jpg", res_ci["keep_names"])

            # Missing keep must abort
            keeps_missing = Path(tmp) / "keeps_missing"
            _touch_dummy(
                keeps_missing,
                [f"example_{i:03d}.jpg" for i in range(1, 12)] + ["example_999.jpg"],
            )
            with self.assertRaises(ValueError):
                match_keeps(photos, keeps_missing, ignore_case=True)

    def test_rejects_contact_sheets_pagination(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            previews = work_dir / "previews"
            previews.mkdir(parents=True)
            df = pd.DataFrame(
                {
                    "filename": [f"example_{i:03d}.jpg" for i in range(35)],
                    "classification_reasons": ["Much softer than neighbouring shots"] * 35,
                    "crop_ratio": [0.05 + i * 0.002 for i in range(35)],
                    "tile_ratio": [0.08 + i * 0.002 for i in range(35)],
                }
            )
            paths = build_rejects_contact_sheets(
                df,
                keep_names={"example_000.jpg"},
                previews_dir=previews,
                work_dir=work_dir,
                per_sheet=30,
            )
            self.assertEqual([p.name for p in paths], ["rejects_sheet_1.jpg", "rejects_sheet_2.jpg"])
            for p in paths:
                self.assertTrue(p.exists())

            empty_paths = build_rejects_contact_sheets(
                df.iloc[0:0],
                keep_names=set(),
                previews_dir=previews,
                work_dir=work_dir / "empty",
                per_sheet=30,
            )
            self.assertEqual([p.name for p in empty_paths], ["rejects_sheet_1.jpg"])
            self.assertTrue(empty_paths[0].exists())

    def test_k_values_restricted_below_24_keeps(self):
        self.assertEqual(_parse_k_values("8,16", keep_count=15), [8])
        self.assertEqual(_parse_k_values("8,16", keep_count=23), [8])
        self.assertEqual(_parse_k_values("8,16", keep_count=24), [8, 16])

    def test_q_baseline_computation(self):
        df = pd.DataFrame(
            {
                "filename": [f"example_{i:03d}.jpg" for i in range(5)],
                "crop_sharpness": [100.0, 20.0, np.nan, 100.0, 100.0],
            }
        )
        q = compute_sharpness_baseline_q(df)
        self.assertAlmostEqual(q[0], 1.0)
        self.assertAlmostEqual(q[1], 0.2)
        self.assertAlmostEqual(q[2], 0.0)

    def test_criteria_pass_and_fail_logic_and_formatting(self):
        passing = [
            {
                "k": 8,
                "valid_seeds": 20,
                "auc_mean": 0.62,
                "auc_std": 0.05,
                "share_auc_gt_05": 0.95,
                "r30_mean": 0.45,
                "r30_std": 0.06,
                "q_auc_mean": 0.50,
            },
            {
                "k": 16,
                "valid_seeds": 20,
                "auc_mean": 0.68,
                "auc_std": 0.04,
                "share_auc_gt_05": 0.95,
                "r30_mean": 0.55,
                "r30_std": 0.05,
                "q_auc_mean": 0.50,
            },
        ]
        c_ok = evaluate_criteria(keep_count=40, keeps_in_reject=2, ranking_rows=passing)
        self.assertTrue(c_ok["r1_pass"])
        self.assertEqual(c_ok["r1_limit"], 2)
        self.assertTrue(c_ok["k1_pass"])
        self.assertTrue(c_ok["k2_pass"])
        self.assertTrue(c_ok["k3_pass"])
        self.assertEqual(c_ok["overall"], "RANKING: SUPPORTED")
        lines_ok = format_criteria_lines(c_ok)
        self.assertEqual(lines_ok[0], "R1: PASS (keeps in REJECT = 2, allowed <= 2)")
        self.assertIn("mean AUC = 0.6800 >= 0.5800", lines_ok[2])
        self.assertIn("mean AUC - Q mean AUC = +0.1800 >= 0.0300", lines_ok[4])

        # Fail K3 (AUC gain over Q < 0.03)
        fail_k3 = [
            {
                "k": 8,
                "valid_seeds": 20,
                "auc_mean": 0.60,
                "auc_std": 0.05,
                "share_auc_gt_05": 0.95,
                "r30_mean": 0.40,
                "r30_std": 0.05,
                "q_auc_mean": 0.585,
            }
        ]
        c_fail = evaluate_criteria(keep_count=18, keeps_in_reject=2, ranking_rows=fail_k3)
        self.assertFalse(c_fail["r1_pass"])
        self.assertEqual(c_fail["r1_limit"], 1)
        self.assertFalse(c_fail["k3_pass"])
        self.assertEqual(
            c_fail["overall"],
            "RANKING: NOT SUPPORTED (ship as experimental command-line tool only)",
        )
        lines_fail = format_criteria_lines(c_fail)
        self.assertEqual(lines_fail[0], "R1: FAIL (keeps in REJECT = 2, allowed <= 1)")

    def test_evaluate_ranking_section_includes_review_metrics(self):
        rng = np.random.RandomState(42)
        n = 50
        is_keep = np.array([1] * 14 + [0] * (n - 14))
        df = pd.DataFrame(
            {
                "filename": [f"example_{i:03d}.jpg" for i in range(n)],
                "classification": ["REVIEW"] * 45 + ["REJECT"] * 5,
                "crop_sharpness": rng.uniform(50, 150, size=n),
                "duplicate_group_id": [f"g{i}" for i in range(n)],
                "is_keep": is_keep,
                "has_face": np.ones(n, dtype=int),
                "face_count": np.ones(n, dtype=float),
                "largest_face_ratio": np.full(n, 0.05),
                "smile_mean": is_keep * 0.7 + rng.uniform(0.0, 0.2, size=n),
                "blink_max": rng.uniform(0.0, 0.2, size=n),
                "jaw_open_mean": rng.uniform(0.0, 0.2, size=n),
                "eye_squint_mean": rng.uniform(0.0, 0.2, size=n),
                "gaze_offset_mean": rng.uniform(0.0, 0.2, size=n),
                "brow_raise_mean": rng.uniform(0.0, 0.2, size=n),
            }
        )
        rows = evaluate_ranking_section(df, k_values=[8], seeds=[0, 1])
        self.assertEqual(len(rows), 1)
        self.assertIn("review_auc_mean", rows[0])
        self.assertIn("review_r30_mean", rows[0])
        self.assertIn("review_q_auc_mean", rows[0])
        self.assertFalse(np.isnan(rows[0]["review_auc_mean"]))


if __name__ == "__main__":
    unittest.main()
