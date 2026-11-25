import logging
import re
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from typing import List
from PIL import Image
import imagehash

from culler.engine.models import ImageRecord

logger = logging.getLogger(__name__)


def _natural_filename_key(filename: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", filename or "")
    ]


def _capture_sort_key(record: ImageRecord):
    if record.exif and record.exif.capture_time:
        return (0, record.exif.capture_time.timestamp(), _natural_filename_key(record.filename))
    return (1, 0.0, _natural_filename_key(record.filename))


class DuplicateDetectionBackend(ABC):
    @abstractmethod
    def extract_features(self, image_path: str) -> str:
        """Extracts features (e.g. hash string or embedding) from an image."""
        pass

    @abstractmethod
    def calculate_distance(self, feature1: str, feature2: str) -> float:
        """Calculates the distance between two features. Lower = more similar."""
        pass


class ImageHashBackend(DuplicateDetectionBackend):
    def __init__(self, hash_size: int = 8):
        self.hash_size = hash_size

    def extract_features(self, image_path: str) -> str:
        try:
            with Image.open(image_path) as img:
                # Use perceptual hash (pHash) which handles minor alterations well
                phash = imagehash.phash(img, hash_size=self.hash_size)
            return str(phash)
        except Exception as e:
            logger.error(f"Error extracting pHash for {image_path}: {e}")
            return ""

    def calculate_distance(self, feature1: str, feature2: str) -> float:
        if not feature1 or not feature2:
            return float("inf")
        try:
            hash1 = imagehash.hex_to_hash(feature1)
            hash2 = imagehash.hex_to_hash(feature2)
            # Hamming distance
            return float(hash1 - hash2)
        except Exception as e:
            logger.error(f"Error calculating distance: {e}")
            return float("inf")


def group_duplicates(
    records: List[ImageRecord],
    backend: DuplicateDetectionBackend = None,
    threshold: float = 10.0,
    time_window_seconds: float = 10.0,
) -> List[ImageRecord]:
    """
    Groups consecutive near-duplicate images by capture time and visual hash,
    assigning duplicate_group_id (burst ID) and burst_size to each record.
    """
    if not backend:
        backend = ImageHashBackend()

    logger.info("Starting duplicate detection grouping...")

    for r in records:
        if r.preview_path and not r.perceptual_hash:
            r.perceptual_hash = backend.extract_features(r.preview_path)

    records = sorted(records, key=_capture_sort_key)

    current_group_id = None
    anchor_record = None
    group_count = 0
    duplicate_count = 0

    for record in records:
        if not record.perceptual_hash:
            continue

        is_duplicate = False
        if anchor_record and anchor_record.perceptual_hash:
            time_diff = 0.0
            if (
                record.exif
                and record.exif.capture_time
                and anchor_record.exif
                and anchor_record.exif.capture_time
            ):
                time_diff = abs(
                    (
                        record.exif.capture_time - anchor_record.exif.capture_time
                    ).total_seconds()
                )

            distance = backend.calculate_distance(
                record.perceptual_hash, anchor_record.perceptual_hash
            )
            record.similarity_score = max(0.0, 1.0 - (distance / 64.0))

            if time_diff <= time_window_seconds and distance <= threshold:
                is_duplicate = True

        if is_duplicate:
            record.duplicate_group_id = current_group_id
            duplicate_count += 1
        else:
            current_group_id = str(uuid.uuid4())[:8]
            record.duplicate_group_id = current_group_id
            record.similarity_score = 1.0
            anchor_record = record
            group_count += 1

    group_sizes = Counter(
        r.duplicate_group_id for r in records if r.duplicate_group_id
    )
    for record in records:
        if record.duplicate_group_id:
            record.burst_size = group_sizes[record.duplicate_group_id]
        else:
            record.burst_size = 1

    logger.info(
        f"Duplicate detection complete: Found {group_count} unique groups covering {duplicate_count} duplicates."
    )
    return records
