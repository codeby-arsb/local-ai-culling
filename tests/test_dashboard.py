import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import culler.dashboard.feedback_server as fs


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


if __name__ == "__main__":
    unittest.main()
