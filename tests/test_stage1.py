import unittest
from culler.engine.models import ImageRecord
from culler.ai.face_eye import analyze_blendshapes, _landmarker
from culler.ai.faces import _face_detector


class FakeBlendshape:
    def __init__(self, category_name: str, score: float):
        self.category_name = category_name
        self.score = score


class TestStage1Fixes(unittest.TestCase):
    def test_lazy_loading_import(self):
        """Verify that importing face_eye and faces does not load models immediately."""
        self.assertIsNone(_landmarker)
        self.assertIsNone(_face_detector)

    def test_analyze_blendshapes_open_eyes(self):
        blendshapes = [
            FakeBlendshape("eyeBlinkLeft", 0.05),
            FakeBlendshape("eyeBlinkRight", 0.08),
            FakeBlendshape("mouthSmileLeft", 0.1),
            FakeBlendshape("mouthSmileRight", 0.1),
            FakeBlendshape("jawOpen", 0.05),
        ]
        eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(blendshapes)
        self.assertEqual(eye_state, "Open")
        self.assertAlmostEqual(raw["blink_left"], 0.05)
        self.assertAlmostEqual(raw["blink_right"], 0.08)

    def test_analyze_blendshapes_both_closed(self):
        blendshapes = [
            FakeBlendshape("eyeBlinkLeft", 0.8),
            FakeBlendshape("eyeBlinkRight", 0.85),
            FakeBlendshape("mouthSmileLeft", 0.1),
            FakeBlendshape("mouthSmileRight", 0.1),
        ]
        eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(blendshapes)
        self.assertEqual(eye_state, "Both Eyes Closed")
        self.assertAlmostEqual(raw["blink_left"], 0.8)
        self.assertAlmostEqual(raw["blink_right"], 0.85)

    def test_analyze_blendshapes_one_closed(self):
        blendshapes = [
            FakeBlendshape("eyeBlinkLeft", 0.75),
            FakeBlendshape("eyeBlinkRight", 0.1),
            FakeBlendshape("mouthSmileLeft", 0.1),
            FakeBlendshape("mouthSmileRight", 0.1),
        ]
        eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(blendshapes)
        self.assertEqual(eye_state, "One Eye Closed")

    def test_analyze_blendshapes_mid_blink_neutral(self):
        # When not smiling (smile <= 0.4), mid_blink_threshold is 0.35.
        # blink of 0.4 should trigger Mid Blink.
        blendshapes = [
            FakeBlendshape("eyeBlinkLeft", 0.4),
            FakeBlendshape("eyeBlinkRight", 0.2),
            FakeBlendshape("mouthSmileLeft", 0.1),
            FakeBlendshape("mouthSmileRight", 0.1),
        ]
        eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(blendshapes)
        self.assertEqual(eye_state, "Mid Blink")

    def test_analyze_blendshapes_smiling_squint_not_mid_blink(self):
        # When smiling (smile > 0.4), mid_blink_threshold_when_smiling is 0.5.
        # Moderate squint of 0.42 must NOT be Mid Blink, but Open.
        blendshapes = [
            FakeBlendshape("eyeBlinkLeft", 0.42),
            FakeBlendshape("eyeBlinkRight", 0.4),
            FakeBlendshape("mouthSmileLeft", 0.6),
            FakeBlendshape("mouthSmileRight", 0.6),
            FakeBlendshape("jawOpen", 0.1),
        ]
        eye_state, eye_score, expr_type, expr_conf, raw = analyze_blendshapes(blendshapes)
        self.assertEqual(eye_state, "Open")
        self.assertEqual(expr_type, "Smile")
        self.assertAlmostEqual(raw["smile_score"], 0.6)

    def test_get_human_readable_reasons_closed_eyes(self):
        # Both Eyes Closed
        r1 = ImageRecord(
            filename="img1.jpg",
            original_path="img1.jpg",
            file_extension=".jpg",
            eye_state="Both Eyes Closed",
        )
        reasons1 = r1.get_human_readable_reasons()
        self.assertIn("⚠ Eyes Closed", reasons1)

        # One Eye Closed
        r2 = ImageRecord(
            filename="img2.jpg",
            original_path="img2.jpg",
            file_extension=".jpg",
            eye_state="One Eye Closed",
        )
        reasons2 = r2.get_human_readable_reasons()
        self.assertIn("⚠ Eyes Closed", reasons2)

        # Legacy "Closed"
        r3 = ImageRecord(
            filename="img3.jpg",
            original_path="img3.jpg",
            file_extension=".jpg",
            eye_state="Closed",
        )
        reasons3 = r3.get_human_readable_reasons()
        self.assertIn("⚠ Eyes Closed", reasons3)

        # Open
        r4 = ImageRecord(
            filename="img4.jpg",
            original_path="img4.jpg",
            file_extension=".jpg",
            eye_state="Open",
        )
        reasons4 = r4.get_human_readable_reasons()
        self.assertNotIn("⚠ Eyes Closed", reasons4)
        self.assertIn("✓ Eyes Open", reasons4)


if __name__ == "__main__":
    unittest.main()
