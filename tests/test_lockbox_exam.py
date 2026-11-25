import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.lockbox_exam import (
    REPO_ROOT,
    _parse_k_values,
    compute_sharpness_baseline_q,
    evaluate_criteria,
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

            # Case-only difference must report and abort
            keeps_case = Path(tmp) / "keeps_case"
            _touch_dummy(
                keeps_case,
                [f"example_{i:03d}.jpg" for i in range(1, 12)] + ["EXAMPLE_012.JPG"],
            )
            with self.assertRaises(ValueError) as ctx:
                match_keeps(photos, keeps_case)
            self.assertIn("case-only", str(ctx.exception).lower())

            # Missing keep must abort
            keeps_missing = Path(tmp) / "keeps_missing"
            _touch_dummy(
                keeps_missing,
                [f"example_{i:03d}.jpg" for i in range(1, 12)] + ["example_999.jpg"],
            )
            with self.assertRaises(ValueError):
                match_keeps(photos, keeps_missing)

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

    def test_criteria_pass_and_fail_logic(self):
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


if __name__ == "__main__":
    unittest.main()
