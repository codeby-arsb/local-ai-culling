import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from scripts.taste_experiment import (
    compute_bootstrap_auc,
    compute_random_metrics,
    evaluate_taste_metrics,
    generate_protocol_i_contact_sheet,
    get_5_fold_boundaries,
    to_rank_pct,
)


class TestTasteExperiment(unittest.TestCase):
    def test_to_rank_pct(self):
        scores = np.array([10.0, 30.0, 20.0])
        ranks = to_rank_pct(scores)
        self.assertAlmostEqual(ranks[0], 0.0)  # lowest
        self.assertAlmostEqual(ranks[1], 1.0)  # highest
        self.assertAlmostEqual(ranks[2], 0.5)  # middle

        # Single element
        single = to_rank_pct(np.array([42.0]))
        self.assertEqual(len(single), 1)
        self.assertAlmostEqual(single[0], 1.0)

    def test_get_5_fold_boundaries(self):
        # 25 photos, with some bursts
        groups = []
        for i in range(25):
            if i in [4, 5]:  # burst of 2 spanning boundary 5
                groups.append("g_burst_1")
            elif i in [14, 15, 16]:  # burst of 3 spanning boundary 15
                groups.append("g_burst_2")
            else:
                groups.append(f"g_{i}")

        df = pd.DataFrame({"duplicate_group_id": groups})
        bounds = get_5_fold_boundaries(df)

        self.assertEqual(len(bounds), 6)
        self.assertEqual(bounds[0], 0)
        self.assertEqual(bounds[-1], 25)

        # Confirm no burst is cut
        for k in range(5):
            fold_indices = set(range(bounds[k], bounds[k + 1]))
            for gid in ["g_burst_1", "g_burst_2"]:
                burst_indices = set(df[df["duplicate_group_id"] == gid].index)
                intersection = fold_indices.intersection(burst_indices)
                # Either all burst members are in this fold or none
                self.assertTrue(len(intersection) == 0 or len(intersection) == len(burst_indices))

    def test_evaluate_taste_metrics_and_bootstrap_auc(self):
        n = 20
        df = pd.DataFrame({
            "duplicate_group_id": [f"grp_{i // 2}" for i in range(n)],
        })
        y_true = np.array([1 if i % 4 == 0 else 0 for i in range(n)])  # 5 keeps
        scores = np.linspace(0.1, 0.9, n)

        metrics = evaluate_taste_metrics(df, y_true, scores, "TestModel", n_bootstraps=50, seed=42)

        pt, lo, hi = compute_bootstrap_auc(df, y_true, scores, n_bootstraps=50, seed=42)
        self.assertAlmostEqual(metrics["auc"], pt)

        self.assertEqual(metrics["model"], "TestModel")
        self.assertEqual(metrics["n_total"], n)
        self.assertEqual(metrics["n_keeps"], 5)
        self.assertIn("recall_top30", metrics)
        self.assertIn("recall_top20", metrics)
        self.assertIn("precision_top15", metrics)
        self.assertIn("burst_agreement_pct", metrics)
        self.assertIn("auc", metrics)
        self.assertTrue(metrics["ci_lower"] <= metrics["auc"] <= metrics["ci_upper"])

        rand_metrics = compute_random_metrics(df, y_true, n_bootstraps=50, seed=42)
        self.assertEqual(rand_metrics["model"], "Random")
        self.assertAlmostEqual(rand_metrics["recall_top30"], 30.0)
        self.assertAlmostEqual(rand_metrics["avg_pct_rank"], 50.0)

    def test_generate_protocol_i_contact_sheet(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = Path(tmp_dir)
            prev_dir = tmp_p / ".internal" / "previews"
            prev_dir.mkdir(parents=True)

            # Create 20 dummy photos and previews
            filenames = []
            for i in range(20):
                fn = f"photo_{i:02d}.jpg"
                filenames.append(fn)
                img = Image.new("RGB", (100, 100), color=(i * 10, 50, 100))
                img.save(prev_dir / f"photo_{i:02d}_12345.jpg", "JPEG")

            df = pd.DataFrame({
                "filename": filenames,
                "in_my_keeps": ["Yes" if i < 10 else "No" for i in range(20)],
            })
            scores = np.linspace(0.1, 0.9, 20)

            out_sheet = tmp_p / "test_sheet.jpg"
            generate_protocol_i_contact_sheet(
                attire_df=df,
                attire_output_dir=tmp_p,
                t1_scores=scores,
                out_path=out_sheet,
                thumb_size=(60, 60),
            )
            self.assertTrue(out_sheet.exists())
            self.assertGreater(out_sheet.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
