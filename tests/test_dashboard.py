import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

import culler.dashboard.feedback_server as fs


def _build_synthetic_output(out_dir: Path) -> None:
    """Builds a minimal synthetic v2 output dir with 36 REVIEW + 4 REJECT photos."""
    (out_dir / ".internal" / "previews").mkdir(parents=True, exist_ok=True)
    rows_cls = []
    rows_exp = []
    # 36 REVIEW photos (some smiling/bright -> picks will prefer smile_mean) + 4 REJECT
    for i in range(40):
        fn = f"example_{i + 1:03d}.jpg"
        is_reject = i >= 36
        cls = "REJECT" if is_reject else "REVIEW"
        is_pos_profile = i < 16
        reasons = (
            "✓ Excellent Editability | ⚠ Much softer than neighbouring shots"
            if is_reject
            else "✓ Excellent Editability"
        )
        rows_cls.append(
            {
                "filename": fn,
                "classification": cls,
                "classification_reasons": "Much softer than neighbouring shots"
                if is_reject
                else "",
                "crop_sharpness": 5.0 if is_reject else 120.0,
                "tile_p90_sharpness": 6.0 if is_reject else 130.0,
                "mean_brightness": 110.0,
                "face_count": 1,
                "has_face": True,
                "smile_mean": 0.85 if is_pos_profile else 0.10,
                "blink_max": 0.10,
                "blink_left": 0.10,
                "blink_right": 0.10,
                "jaw_open_mean": 0.15 if is_pos_profile else 0.05,
                "eye_squint_mean": 0.10,
                "gaze_offset_mean": 0.05 if is_pos_profile else 0.40,
                "brow_raise_mean": 0.15,
                "duplicate_group_id": "burst_a" if i in (0, 8) else f"g_{i:03d}",
                "burst_size": 2 if i in (0, 8) else 1,
            }
        )
        rows_exp.append(
            {
                "Export Rank": "" if is_reject else i + 1,
                "Filename": fn,
                "Decision": cls,
                "Editability": 80.0,
                "Expression": "Smile" if is_pos_profile else "Neutral",
                "Eye State": "Open",
                "Face Count": 1,
                "Reasons": reasons,
                "Duplicate Group": "burst_a" if i in (0, 8) else f"g_{i:03d}",
                "Burst Size": 2 if i in (0, 8) else 1,
                "Recovery Failure": "",
                "Source Path": f"photos/{fn}",
            }
        )

    pd.DataFrame(rows_cls).to_csv(out_dir / "classification.csv", index=False)
    pd.DataFrame(rows_exp).to_csv(out_dir / "final_export.csv", index=False)


class TestDashboard(unittest.TestCase):
    def test_dashboard_import(self):
        try:
            from culler.dashboard.feedback_server import app  # noqa: F401
        except ImportError as e:
            self.fail(f"Dashboard import failed: {e}")

    def test_serve_image_preview_vs_original_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for d in [
                out_dir / ".internal" / "previews",
                out_dir / "review_preview",
                out_dir / "REVIEW",
            ]:
                d.mkdir(parents=True, exist_ok=True)

            jpg_orig_bytes = b"ORIGINAL_JPEG_BYTES_1234567890"
            jpg_prev_bytes = b"PREVIEW_JPEG_BYTES"
            raw_prev_bytes = b"RAW_PREVIEW_BYTES"

            (out_dir / "REVIEW" / "example_001.jpg").write_bytes(jpg_orig_bytes)
            (out_dir / "review_preview" / "example_001.jpg").write_bytes(jpg_prev_bytes)
            (out_dir / ".internal" / "previews" / "example_001_111.jpg").write_bytes(
                jpg_prev_bytes
            )

            (out_dir / "REVIEW" / "example_002.arw").write_bytes(b"RAW_BINARY_DATA")
            (out_dir / ".internal" / "previews" / "example_002_222.jpg").write_bytes(
                raw_prev_bytes
            )

            prev_global = fs._OUTPUT_DIR
            fs._OUTPUT_DIR = str(out_dir)
            try:
                client = TestClient(fs.app)
                r_prev = client.get("/api/images/example_001.jpg?mode=preview")
                r_orig = client.get("/api/images/example_001.jpg?mode=original")
                self.assertEqual(r_prev.status_code, 200)
                self.assertEqual(r_orig.status_code, 200)
                self.assertEqual(r_prev.content, jpg_prev_bytes)
                self.assertEqual(r_orig.content, jpg_orig_bytes)

                # RAW files return cached preview in both preview and original modes
                r_raw_prev = client.get("/api/images/example_002.arw?mode=preview")
                r_raw_orig = client.get("/api/images/example_002.arw?mode=original")
                self.assertEqual(r_raw_prev.status_code, 200)
                self.assertEqual(r_raw_orig.status_code, 200)
                self.assertEqual(r_raw_prev.content, raw_prev_bytes)
                self.assertEqual(r_raw_orig.content, raw_prev_bytes)
            finally:
                fs._OUTPUT_DIR = prev_global

    def test_api_rank_requires_eight_latest_keeps_and_ranks_undecided_review_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            _build_synthetic_output(out_dir)

            prev_global = fs._OUTPUT_DIR
            fs._OUTPUT_DIR = str(out_dir)
            try:
                client = TestClient(fs.app)

                # Index contains rank button, restore button, and exact experimental note
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                self.assertIn("Rank by my picks (experimental)", home.text)
                self.assertIn("Back to capture order", home.text)
                self.assertIn(
                    "Experimental. Sorted by similarity to your picks. After 16 picks on three test shoots, 35% to 58%",
                    home.text,
                )
                self.assertIn(
                    "Leaning on right now (changes with your picks):", home.text
                )

                # 0 picks -> 400
                r0 = client.post("/api/rank")
                self.assertEqual(r0.status_code, 400)
                self.assertEqual(
                    r0.json()["message"],
                    "Mark at least 8 photos as KEEP first; you have 0.",
                )

                # Post 7 KEEP decisions -> 400 with count 7
                for i in range(1, 8):
                    resp = client.post(
                        "/api/feedback",
                        json={
                            "filename": f"example_{i:03d}.jpg",
                            "ai_classification": "REVIEW",
                            "photographer_decision": "KEEP",
                        },
                    )
                    self.assertEqual(resp.status_code, 200)

                r7 = client.post("/api/rank")
                self.assertEqual(r7.status_code, 400)
                self.assertEqual(
                    r7.json()["message"],
                    "Mark at least 8 photos as KEEP first; you have 7.",
                )

                # Post 8th KEEP and one decided REVIEW/SKIPPED, plus snapshot files before /api/rank
                client.post(
                    "/api/feedback",
                    json={
                        "filename": "example_008.jpg",
                        "ai_classification": "REVIEW",
                        "photographer_decision": "KEEP",
                    },
                )
                # Mark example_009 as KEEP too (shares burst_a with example_001) then test latest decision
                client.post(
                    "/api/feedback",
                    json={
                        "filename": "example_010.jpg",
                        "ai_classification": "REVIEW",
                        "photographer_decision": "REVIEW",
                    },
                )

                feedback_csv = out_dir / ".internal" / "photographer_feedback.csv"
                before_files = {
                    p.relative_to(out_dir): p.read_bytes()
                    for p in out_dir.rglob("*")
                    if p.is_file()
                }

                r_ok1 = client.post("/api/rank")
                r_ok2 = client.post("/api/rank")
                self.assertEqual(r_ok1.status_code, 200)
                self.assertEqual(r_ok1.json(), r_ok2.json())  # deterministic

                # /api/rank writes nothing
                after_files = {
                    p.relative_to(out_dir): p.read_bytes()
                    for p in out_dir.rglob("*")
                    if p.is_file()
                }
                self.assertEqual(before_files, after_files)

                payload = r_ok1.json()
                self.assertEqual(payload["pick_count"], 8)
                self.assertEqual(len(payload["top_weights"]), 3)

                ranked_names = [item["filename"] for item in payload["ranked"]]
                # 36 REVIEW - 8 KEEP picks - 1 decided REVIEW (example_010) = 27 undecided REVIEW photos
                self.assertEqual(len(ranked_names), 27)
                ranks = [item["rank"] for item in payload["ranked"]]
                self.assertEqual(ranks, list(range(1, 28)))

                # Neither REJECT photos (037..040) nor decided photos (001..008, 010) appear
                for excluded in [f"example_{i:03d}.jpg" for i in range(1, 9)] + [
                    "example_010.jpg",
                    "example_037.jpg",
                    "example_038.jpg",
                    "example_039.jpg",
                    "example_040.jpg",
                ]:
                    self.assertNotIn(excluded, ranked_names)

                # example_009 is burst-mate of example_001 -> in_pick_burst=True
                by_name = {item["filename"]: item for item in payload["ranked"]}
                self.assertTrue(by_name["example_009.jpg"]["in_pick_burst"])
                self.assertFalse(by_name["example_011.jpg"]["in_pick_burst"])

                # Latest decision wins: change example_008 from KEEP to REJECT -> drops to 7 picks -> 400
                client.post(
                    "/api/feedback",
                    json={
                        "filename": "example_008.jpg",
                        "ai_classification": "REVIEW",
                        "photographer_decision": "REJECT",
                    },
                )
                r_changed = client.post("/api/rank")
                self.assertEqual(r_changed.status_code, 400)
                self.assertEqual(
                    r_changed.json()["message"],
                    "Mark at least 8 photos as KEEP first; you have 7.",
                )
                self.assertTrue(feedback_csv.exists())
                # Ensure json serialization valid
                self.assertTrue(isinstance(json.dumps(payload), str))
            finally:
                fs._OUTPUT_DIR = prev_global


if __name__ == "__main__":
    unittest.main()
