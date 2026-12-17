import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import culler.ai.faces as faces
import culler.dashboard.feedback_server as fs
from culler.engine.cache import CacheManager
from culler.engine.io.export import run_final_export
from culler.engine.io.ingestion import ingest_folder, make_filenames_unique
from culler.engine.io.preview import (
    PREVIEW_INDEX_NAME,
    generate_preview,
    preview_cache_key,
    write_preview_index,
)
from culler.engine.models import ImageRecord

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _write_jpeg(path: Path, size=(64, 48), color=(120, 80, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")


def _record(path: Path, filename: str = None) -> ImageRecord:
    return ImageRecord(
        original_path=str(path),
        filename=filename or path.name,
        file_extension=path.suffix.lower(),
    )


class TestPreviewCacheKey(unittest.TestCase):
    def test_key_is_identical_in_a_separate_python_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "DSC00001.JPG"
            _write_jpeg(photo)
            code = (
                "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]);"
                "from culler.engine.io.preview import preview_cache_key;"
                "print(preview_cache_key(Path(sys.argv[2])))"
            )
            env = dict(os.environ, PYTHONHASHSEED="random")
            other = subprocess.run(
                [sys.executable, "-c", code, SRC_DIR, str(photo)],
                capture_output=True, text=True, check=True, env=env,
            ).stdout.strip()
            self.assertEqual(other, preview_cache_key(photo))

    def test_key_changes_when_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "DSC00001.JPG"
            _write_jpeg(photo)
            before = preview_cache_key(photo)
            later = time.time() + 5
            os.utime(photo, (later, later))
            self.assertNotEqual(before, preview_cache_key(photo))

    def test_second_run_reuses_cached_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "in" / "DSC00001.JPG"
            _write_jpeg(photo)
            cache = Path(tmp) / "cache"
            cache.mkdir()
            first = generate_preview(_record(photo), cache).preview_path
            mtime = Path(first).stat().st_mtime_ns
            second = generate_preview(_record(photo), cache).preview_path
            self.assertEqual(first, second)
            self.assertEqual(mtime, Path(second).stat().st_mtime_ns)
            self.assertEqual(len(list(cache.iterdir())), 1)


class TestDashboardPreviewLookup(unittest.TestCase):
    def test_index_gives_exact_preview_for_raw_jpeg_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            previews = out / ".internal" / "previews"
            previews.mkdir(parents=True)
            raw = _record(Path("/x/IMG_1.CR2"))
            jpg = _record(Path("/x/IMG_1.JPG"))
            raw.preview_path = str(previews / "IMG_1.CR2.aaaa.jpg")
            jpg.preview_path = str(previews / "IMG_1.JPG.bbbb.jpg")
            for r in (raw, jpg):
                Path(r.preview_path).write_bytes(b"x")
            write_preview_index([raw, jpg], out / ".internal")

            self.assertTrue((out / ".internal" / PREVIEW_INDEX_NAME).exists())
            self.assertEqual(fs._find_preview_file(out, "IMG_1.CR2").name, "IMG_1.CR2.aaaa.jpg")
            self.assertEqual(fs._find_preview_file(out, "IMG_1.JPG").name, "IMG_1.JPG.bbbb.jpg")
            self.assertIsNone(fs._find_preview_file(out, "IMG_2.CR2"))

    def test_legacy_output_without_index_matches_only_its_own_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            previews = out / ".internal" / "previews"
            previews.mkdir(parents=True)
            (previews / "IMG_1_2_-555.jpg").write_bytes(b"other photo")
            (previews / "IMG_1_-123.jpg").write_bytes(b"this photo")
            self.assertEqual(fs._find_preview_file(out, "IMG_1.CR2").name, "IMG_1_-123.jpg")


class TestCacheLimitKeepsCurrentRun(unittest.TestCase):
    def test_only_previews_from_earlier_runs_are_evicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            payload = b"0" * 400_000
            old = [cache / f"old_{i}.jpg" for i in range(3)]
            current = [cache / f"cur_{i}.jpg" for i in range(3)]
            for i, f in enumerate(old + current):
                f.write_bytes(payload)
                os.utime(f, (1_000_000 + i, 1_000_000 + i))

            CacheManager(cache, max_size_mb=0.5).enforce_limits(protected=[str(p) for p in current])

            self.assertTrue(all(p.exists() for p in current))
            self.assertFalse(any(p.exists() for p in old))


class TestDuplicateFilenames(unittest.TestCase):
    def test_same_name_in_two_folders_gets_unique_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "shoot"
            _write_jpeg(root / "CamA" / "DSC00001.JPG")
            _write_jpeg(root / "CamB" / "DSC00001.JPG")
            _write_jpeg(root / "CamB" / "dsc00002.jpg")
            _write_jpeg(root / "CamC" / "DSC00002.JPG")
            records = ingest_folder(root)
            names = sorted(r.filename for r in records)
            self.assertEqual(
                names,
                ["CamB__DSC00001.JPG", "CamC__DSC00002.JPG", "DSC00001.JPG", "dsc00002.jpg"],
            )
            self.assertEqual(len({n.casefold() for n in names}), 4)

    def test_rename_never_takes_the_name_of_a_real_file(self):
        root = Path("/shoot")
        records = [
            _record(root / "CamA" / "DSC1.JPG"),
            _record(root / "CamB" / "DSC1.JPG"),
            _record(root / "CamZ" / "CamB__DSC1.JPG"),
        ]
        make_filenames_unique(records, root)
        names = [r.filename for r in records]
        self.assertEqual(len(set(names)), 3)
        self.assertIn("CamB__DSC1.JPG", names)

    def test_export_links_every_photo_when_names_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "shoot"
            _write_jpeg(root / "CamA" / "DSC00001.JPG", color=(10, 10, 10))
            _write_jpeg(root / "CamB" / "DSC00001.JPG", color=(200, 200, 200))
            records = ingest_folder(root)
            for r in records:
                r.classification = "REVIEW"
            out = Path(tmp) / "out"
            out.mkdir()
            run_final_export(records, out)
            linked = sorted(p.name for p in (out / "REVIEW").iterdir())
            self.assertEqual(linked, ["CamB__DSC00001.JPG", "DSC00001.JPG"])
            for r in records:
                self.assertTrue(os.path.samefile(r.original_path, out / "REVIEW" / r.filename))


class TestRawFacesUseEmbeddedPreview(unittest.TestCase):
    def _raw_record(self, tmp: Path) -> ImageRecord:
        preview = tmp / "preview.jpg"
        Image.new("RGB", (1620, 1080), (50, 50, 50)).save(preview)
        rec = _record(tmp / "DSC00001.ARW")
        rec.preview_path = str(preview)
        rec.preview_width, rec.preview_height = 1620, 1080
        return rec

    def test_raw_uses_larger_embedded_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw_record(Path(tmp))
            big = Image.new("RGB", (6000, 4000), (90, 90, 90))
            with mock.patch.object(faces, "open_raw_embedded_image", return_value=big):
                img = faces._load_full_resolution_bgr(rec)
            self.assertEqual(img.shape[:2], (4000, 6000))

    def test_raw_falls_back_to_cached_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._raw_record(Path(tmp))
            small = Image.new("RGB", (160, 120))
            for embedded in (None, small):
                with mock.patch.object(faces, "open_raw_embedded_image", return_value=embedded):
                    img = faces._load_full_resolution_bgr(rec)
                self.assertEqual(img.shape[:2], (1080, 1620))
            with mock.patch.object(faces, "open_raw_embedded_image", side_effect=OSError("bad raw")):
                img = faces._load_full_resolution_bgr(rec)
            self.assertIsInstance(img, np.ndarray)
            self.assertEqual(img.shape[:2], (1080, 1620))


class TestPreviewIndexFile(unittest.TestCase):
    def test_index_skips_records_without_previews(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = _record(Path("/x/a.jpg"))
            a.preview_path = "/cache/a.jpg.1.jpg"
            b = _record(Path("/x/b.jpg"))
            path = write_preview_index([a, b], Path(tmp))
            self.assertEqual(json.loads(path.read_text()), {"a.jpg": "a.jpg.1.jpg"})


if __name__ == "__main__":
    unittest.main()
