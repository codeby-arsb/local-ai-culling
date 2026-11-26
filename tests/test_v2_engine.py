import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from culler.ai.classification import (
    REASON_BLACK,
    REASON_EYES_CLOSED,
    REASON_SOFTER,
    REASON_WHITE,
    classify_records,
)
from culler.ai.duplicates import group_duplicates
from culler.ai.face_eye import eyes_closed
from culler.ai.faces import detect_faces_yunet, process_faces
from culler.ai.sharpness import (
    compute_crop_sharpness,
    compute_mean_brightness,
    compute_tile_p90_sharpness,
)
from culler.engine.config import AppConfig
from culler.engine.io.ingestion import ingest_folder
from culler.engine.models import ExifData, ImageRecord


class _FakeCategory:
    def __init__(self, category_name: str, score: float):
        self.category_name = category_name
        self.score = score


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class _FakeLandmarkerResult:
    def __init__(self, face_blendshapes, face_landmarks):
        self.face_blendshapes = face_blendshapes
        self.face_landmarks = face_landmarks


class _FakeLandmarker:
    def __init__(self, result_fn):
        self.result_fn = result_fn
        self.seen_crop_shapes = []

    def detect(self, mp_image):
        arr = mp_image.numpy_view()
        self.seen_crop_shapes.append(arr.shape[:2])
        return self.result_fn(arr)


class _FakeYuNet:
    def __init__(self, raw_rows):
        self.raw_rows = raw_rows
        self.last_input_size = None

    def setInputSize(self, sz):
        self.last_input_size = sz

    def setScoreThreshold(self, thresh):
        self.last_thresh = thresh

    def detect(self, img):
        if len(self.raw_rows) == 0:
            return 1, None
        return 1, np.array(self.raw_rows, dtype=np.float32)


def _make_record(
    filename: str,
    crop_sharpness=100.0,
    tile_p90_sharpness=100.0,
    mean_brightness=120.0,
    face_count=0,
    eye_state=None,
    smile_mean=None,
    blink_left=None,
    blink_right=None,
    capture_time=None,
) -> ImageRecord:
    return ImageRecord(
        original_path=f"/tmp/{filename}",
        filename=filename,
        file_extension=".jpg",
        exif=ExifData(capture_time=capture_time),
        crop_sharpness=crop_sharpness,
        tile_p90_sharpness=tile_p90_sharpness,
        mean_brightness=mean_brightness,
        face_count=face_count,
        eye_state=eye_state,
        smile_mean=smile_mean,
        blink_left=blink_left,
        blink_right=blink_right,
    )


class TestV2Engine(unittest.TestCase):
    def setUp(self):
        AppConfig._config = {}

    def test_crop_and_tile_p90_sharpness(self):
        # Sharp checkerboard in center 50%, uniform flat border
        img = np.zeros((200, 200), dtype=np.uint8)
        y1, y2 = 50, 150
        x1, x2 = 50, 150
        for r in range(y1, y2, 4):
            for c in range(x1, x2, 4):
                if ((r + c) // 4) % 2 == 0:
                    img[r : r + 4, c : c + 4] = 255

        sharp_center = compute_crop_sharpness(img)
        self.assertGreater(sharp_center, 100.0)

        # Invert: sharp only outside center 50%, uniform flat inside center 50%
        img_border = np.zeros((200, 200), dtype=np.uint8)
        for r in range(0, 200, 4):
            for c in range(0, 200, 4):
                if ((r + c) // 4) % 2 == 0:
                    img_border[r : r + 4, c : c + 4] = 255
        img_border[50:150, 50:150] = 0

        flat_center = compute_crop_sharpness(img_border)
        self.assertEqual(flat_center, 0.0)
        # Border has sharp outer tiles while center is flat -> tile_p90 remains high
        self.assertGreater(compute_tile_p90_sharpness(img_border), 100.0)
        # Completely flat image -> tile_p90 is 0.0
        self.assertEqual(compute_tile_p90_sharpness(np.zeros((64, 64), dtype=np.uint8)), 0.0)

    def test_soft_everywhere_rule_variants_missing_and_zero_median(self):
        AppConfig._config = {
            "rules": {
                "sharpness_ratio": 0.20,
                "sharpness_window": 9,
                "brightness_min": 12,
                "brightness_max": 245,
            }
        }
        t0 = datetime(2026, 1, 1, 10, 0, 0)
        # 11-photo window covers most records with crop=100, tile=100 anchors -> median = 100
        recs = [
            _make_record("example_01.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=1)),
            _make_record("example_02.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=2)),
            _make_record("example_03.jpg", crop_sharpness=10.0, tile_p90_sharpness=10.0, capture_time=t0 + timedelta(seconds=3)),
            _make_record("example_04.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=4)),
            _make_record("example_05.jpg", crop_sharpness=10.0, tile_p90_sharpness=50.0, capture_time=t0 + timedelta(seconds=5)),
            _make_record("example_06.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=6)),
            _make_record("example_07.jpg", crop_sharpness=50.0, tile_p90_sharpness=10.0, capture_time=t0 + timedelta(seconds=7)),
            _make_record("example_08.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=8)),
            _make_record("example_09.jpg", crop_sharpness=None, tile_p90_sharpness=10.0, capture_time=t0 + timedelta(seconds=9)),
            _make_record("example_10.jpg", crop_sharpness=10.0, tile_p90_sharpness=None, capture_time=t0 + timedelta(seconds=10)),
            _make_record("example_11.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=11)),
            _make_record("example_12.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=12)),
            _make_record("example_13.jpg", crop_sharpness=100.0, tile_p90_sharpness=100.0, capture_time=t0 + timedelta(seconds=13)),
        ]
        # Reverse input order to verify capture-order sorting is preserved
        ordered = classify_records(list(reversed(recs)))
        by_name = {r.filename: r for r in ordered}

        # Both crop_ratio (0.10 < 0.20) AND tile_ratio (0.10 < 0.20) low -> REJECT
        self.assertEqual(by_name["example_03.jpg"].classification, "REJECT")
        self.assertIn(REASON_SOFTER, by_name["example_03.jpg"].classification_reasons)

        # Only crop_ratio low (0.10 < 0.20, tile_ratio = 0.50 >= 0.20) -> REVIEW
        self.assertEqual(by_name["example_05.jpg"].classification, "REVIEW")
        # Only tile_ratio low -> REVIEW
        self.assertEqual(by_name["example_07.jpg"].classification, "REVIEW")
        # Missing crop_sharpness or tile_p90_sharpness -> rule skipped -> REVIEW
        self.assertEqual(by_name["example_09.jpg"].classification, "REVIEW")
        self.assertEqual(by_name["example_10.jpg"].classification, "REVIEW")
        # Sharp records stay REVIEW (never KEEP)
        self.assertEqual(by_name["example_12.jpg"].classification, "REVIEW")

        # Zero median on either metric skips the rule cleanly -> REVIEW
        zero_recs = [
            _make_record("example_001.jpg", crop_sharpness=0.0, tile_p90_sharpness=100.0),
            _make_record("example_002.jpg", crop_sharpness=0.0, tile_p90_sharpness=10.0),
            _make_record("example_003.jpg", crop_sharpness=0.0, tile_p90_sharpness=100.0),
        ]
        classify_records(zero_recs)
        for zr in zero_recs:
            self.assertEqual(zr.classification, "REVIEW")

    def test_ingestion_skips_dotfiles_and_logs_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "example_001.jpg"
            cv2.imwrite(str(img_path), np.full((32, 32, 3), 120, dtype=np.uint8))
            (root / ".DS_Store").write_bytes(b"finder")
            (root / "._example_001.jpg").write_bytes(b"appledouble")
            (root / "example_001.xmp").write_text("<xmp/>", encoding="utf-8")

            with self.assertLogs("culler.engine.io.ingestion", level="INFO") as cm:
                recs = ingest_folder(root)

            self.assertEqual([r.filename for r in recs], ["example_001.jpg"])
            joined = "\n".join(cm.output)
            self.assertIn("Ingested 1 images.", joined)
            self.assertIn("Skipped 3 non-image files:", joined)
            self.assertIn(".DS_Store x1", joined)
            self.assertIn("._* x1", joined)
            self.assertIn(".xmp x1", joined)

    def test_brightness_rule(self):
        dark = np.full((64, 64), 5, dtype=np.uint8)
        bright = np.full((64, 64), 250, dtype=np.uint8)
        ok = np.full((64, 64), 120, dtype=np.uint8)

        self.assertAlmostEqual(compute_mean_brightness(dark), 5.0)
        recs = [
            _make_record("example_001.jpg", crop_sharpness=100.0, mean_brightness=compute_mean_brightness(dark)),
            _make_record("example_002.jpg", crop_sharpness=100.0, mean_brightness=compute_mean_brightness(bright)),
            _make_record("example_003.jpg", crop_sharpness=100.0, mean_brightness=compute_mean_brightness(ok)),
        ]
        classify_records(recs)
        self.assertEqual(recs[0].classification, "REJECT")
        self.assertIn(REASON_BLACK, recs[0].classification_reasons)
        self.assertEqual(recs[1].classification, "REJECT")
        self.assertIn(REASON_WHITE, recs[1].classification_reasons)
        self.assertEqual(recs[2].classification, "REVIEW")

    def test_eyes_closed_helper(self):
        cfg = {"expression": {"closed_mean_threshold": 0.6, "closed_min_threshold": 0.5}}
        # Both eyes high -> closed
        self.assertTrue(eyes_closed(0.75, 0.80, cfg))
        # Asymmetric blink with mean >= 0.6 and min >= 0.5 -> closed
        self.assertTrue(eyes_closed(0.56, 0.76, cfg))
        # One eye closed (0.85), other open (0.10) -> mean=0.475 < 0.6 & min=0.10 < 0.5 -> False
        self.assertFalse(eyes_closed(0.85, 0.10, cfg))
        # Mean >= 0.6 (0.625) but min < 0.5 (0.40) -> False
        self.assertFalse(eyes_closed(0.85, 0.40, cfg))
        # Missing values -> False
        self.assertFalse(eyes_closed(None, 0.80, cfg))

    def test_closed_eyes_rule_single_vs_multiface_and_smile(self):
        recs = [
            # Single face, eyes_closed True, smile < 0.4 -> REJECT
            _make_record(
                "example_001.jpg",
                face_count=1,
                blink_left=0.58,
                blink_right=0.83,
                smile_mean=0.2,
            ),
            # Single face, eyes_closed True, smile >= 0.4 -> REVIEW
            _make_record(
                "example_002.jpg",
                face_count=1,
                blink_left=0.75,
                blink_right=0.80,
                smile_mean=0.5,
            ),
            # Multi-face (2 faces), never rejected for blinking -> REVIEW
            _make_record(
                "example_003.jpg",
                face_count=2,
                blink_left=0.75,
                blink_right=0.80,
                smile_mean=0.1,
            ),
        ]
        classify_records(recs)
        self.assertEqual(recs[0].classification, "REJECT")
        self.assertIn(REASON_EYES_CLOSED, recs[0].classification_reasons)
        self.assertEqual(recs[1].classification, "REVIEW")
        self.assertEqual(recs[2].classification, "REVIEW")

    def test_config_defaults_and_legacy_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "legacy_config.yml"
            cfg_path.write_text(
                "modules:\n  confidence_engine: true\n"
                "confidence:\n  midpoint_keep: 60\n  burst_cap: 55\n"
                "expression:\n  closed_threshold: 0.65\n",
                encoding="utf-8",
            )
            AppConfig.load(str(cfg_path))
            self.assertAlmostEqual(AppConfig.get("rules.sharpness_ratio"), 0.20)
            self.assertEqual(AppConfig.get("rules.sharpness_window"), 41)
            self.assertEqual(AppConfig.get("rules.brightness_min"), 12)
            self.assertEqual(AppConfig.get("rules.brightness_max"), 245)
            self.assertAlmostEqual(AppConfig.get("faces.detector_score"), 0.7)
            self.assertEqual(AppConfig.get("faces.max_side"), 3000)
            self.assertAlmostEqual(AppConfig.get("expression.closed_threshold"), 0.65)
            self.assertEqual(AppConfig.get("export.mode"), "hardlink")

    def test_faces_module_with_mocked_detector_and_landmarker(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "example_001.jpg"
            # Large enough height > max_side (e.g. 400x400 with max_side=200 -> scale 0.5)
            synth = np.full((400, 400, 3), 140, dtype=np.uint8)
            cv2.imwrite(str(img_path), synth)

            AppConfig._config = {"faces": {"detector_score": 0.7, "max_side": 200}}

            # One face above 0.7 in scaled 200x200 space: box (40, 40, 20, 20) -> maps back to (80, 80, 40, 40)
            # One false positive below 0.7 that must be filtered out
            fake_det = _FakeYuNet(
                [
                    [40.0, 40.0, 20.0, 20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.90],
                    [10.0, 10.0, 20.0, 20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.55],
                ]
            )

            # Check scaling helper directly
            dets = detect_faces_yunet(synth, fake_det, score_threshold=0.7, max_side=200)
            self.assertEqual(len(dets), 1)
            self.assertAlmostEqual(dets[0]["box"][0], 80.0, places=1)
            self.assertAlmostEqual(dets[0]["box"][2], 40.0, places=1)

            def _res_fn(_crop):
                bs = [
                    _FakeCategory("eyeBlinkLeft", 0.75),
                    _FakeCategory("eyeBlinkRight", 0.80),
                    _FakeCategory("mouthSmileLeft", 0.10),
                    _FakeCategory("mouthSmileRight", 0.20),
                    _FakeCategory("jawOpen", 0.05),
                    _FakeCategory("eyeSquintLeft", 0.30),
                    _FakeCategory("eyeSquintRight", 0.10),
                    _FakeCategory("eyeLookOutLeft", 0.25),
                    _FakeCategory("browInnerUp", 0.40),
                ]
                lms = [_FakeLandmark(0.5, 0.5) for _ in range(5)]
                return _FakeLandmarkerResult([bs], [lms])

            fake_lm = _FakeLandmarker(_res_fn)

            rec = ImageRecord(
                original_path=str(img_path),
                filename="example_001.jpg",
                file_extension=".jpg",
                preview_width=400,
                preview_height=400,
            )

            with patch("culler.ai.faces.get_face_detector", return_value=fake_det), patch(
                "culler.ai.faces.get_face_landmarker", return_value=fake_lm
            ):
                out = process_faces(rec)

            # Crop (40x40 + 30% margin -> 64x64) must be upscaled to min_short_side >= 256
            self.assertEqual(len(fake_lm.seen_crop_shapes), 1)
            self.assertGreaterEqual(min(fake_lm.seen_crop_shapes[0]), 256)

            self.assertEqual(out.face_count, 1)
            self.assertTrue(out.has_face)
            self.assertEqual(out.eye_state, "Both Eyes Closed")
            self.assertAlmostEqual(out.blink_left, 0.75)
            self.assertAlmostEqual(out.blink_right, 0.80)
            self.assertAlmostEqual(out.smile_mean, 0.15)
            self.assertAlmostEqual(out.blink_max, 0.80)
            self.assertAlmostEqual(out.jaw_open_mean, 0.05)
            self.assertAlmostEqual(out.eye_squint_mean, 0.20)
            self.assertAlmostEqual(out.gaze_offset_mean, 0.25)
            self.assertAlmostEqual(out.brow_raise_mean, 0.40)

            # Verify 2 faces suppresses record-level eye_state while aggregating means
            fake_det_two = _FakeYuNet(
                [
                    [40.0, 40.0, 20.0, 20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.90],
                    [100.0, 100.0, 25.0, 25.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.85],
                ]
            )
            rec2 = ImageRecord(
                original_path=str(img_path),
                filename="example_002.jpg",
                file_extension=".jpg",
                preview_width=400,
                preview_height=400,
            )
            with patch("culler.ai.faces.get_face_detector", return_value=fake_det_two), patch(
                "culler.ai.faces.get_face_landmarker", return_value=fake_lm
            ):
                out2 = process_faces(rec2)
            self.assertEqual(out2.face_count, 2)
            self.assertIsNone(out2.eye_state)
            self.assertIsNone(out2.blink_left)
            self.assertIsNone(out2.blink_right)
            self.assertAlmostEqual(out2.smile_mean, 0.15)

    def test_group_duplicates_sets_burst_size_without_best_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "example_001.jpg"
            p2 = Path(tmp) / "example_002.jpg"
            img = np.full((64, 64, 3), 100, dtype=np.uint8)
            cv2.imwrite(str(p1), img)
            cv2.imwrite(str(p2), img)
            t0 = datetime(2026, 1, 1, 12, 0, 0)
            r1 = ImageRecord(
                original_path=str(p1),
                preview_path=str(p1),
                filename="example_001.jpg",
                file_extension=".jpg",
                exif=ExifData(capture_time=t0),
            )
            r2 = ImageRecord(
                original_path=str(p2),
                preview_path=str(p2),
                filename="example_002.jpg",
                file_extension=".jpg",
                exif=ExifData(capture_time=t0 + timedelta(seconds=1)),
            )
            grouped = group_duplicates([r1, r2])
            self.assertEqual(grouped[0].duplicate_group_id, grouped[1].duplicate_group_id)
            self.assertEqual(grouped[0].burst_size, 2)
            self.assertFalse(hasattr(grouped[0], "is_best_frame"))

    def test_pipeline_imports_without_ultralytics(self):
        modules_to_test = [
            "culler.engine.config",
            "culler.engine.models",
            "culler.engine.pipeline",
            "culler.ai.sharpness",
            "culler.ai.faces",
            "culler.ai.duplicates",
            "culler.ai.classification",
            "culler.engine.analysis.metadata",
            "culler.engine.analysis.profiler",
            "culler.engine.io.export",
            "culler.engine.io.visual_export",
            "culler.dashboard.feedback_server",
        ]
        saved = {m: sys.modules.get(m) for m in ["ultralytics", *modules_to_test]}
        try:
            sys.modules["ultralytics"] = None
            for m in modules_to_test:
                sys.modules.pop(m, None)
            for m in modules_to_test:
                __import__(m)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
