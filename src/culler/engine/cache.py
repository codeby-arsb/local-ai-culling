import logging
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


class CacheManager:
    def __init__(self, cache_dir: Path, max_size_mb: float = 500.0):
        self.cache_dir = cache_dir
        self.max_size_bytes = max_size_mb * 1024 * 1024

    def enforce_limits(self, protected: Optional[Iterable[str]] = None):
        """
        Trims the preview cache to max size by deleting the oldest previews that are
        NOT in `protected`. Previews of the current run must be passed as `protected`:
        the dashboard serves them (RAW photos have no other browser-viewable image),
        so they are never deleted, even if they alone exceed the limit.
        """
        if not self.cache_dir.exists() or not self.cache_dir.is_dir():
            logger.debug("Cache directory does not exist. Nothing to enforce.")
            return

        protected_names = {Path(p).name for p in (protected or []) if p}

        files = [
            f
            for f in self.cache_dir.iterdir()
            if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png", ".tmp"]
        ]

        total_size = sum(f.stat().st_size for f in files)
        limit_mb = self.max_size_bytes / (1024 * 1024)

        if total_size <= self.max_size_bytes:
            logger.info(
                f"Cache size is {total_size / (1024 * 1024):.2f} MB. Limit: {limit_mb:.2f} MB. No cleanup needed."
            )
            return

        logger.info(
            f"Cache size {total_size / (1024 * 1024):.2f} MB exceeds limit {limit_mb:.2f} MB. "
            "Removing previews from earlier runs..."
        )

        evictable = [f for f in files if f.name not in protected_names]
        # Oldest first
        evictable.sort(key=lambda x: x.stat().st_mtime)

        freed_space = 0
        deleted_count = 0

        for f in evictable:
            if total_size <= self.max_size_bytes:
                break
            size = f.stat().st_size
            try:
                f.unlink()
                freed_space += size
                total_size -= size
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete cached preview {f}: {e}")

        logger.info(
            f"Cache cleanup complete. Deleted {deleted_count} files, freed {freed_space / (1024 * 1024):.2f} MB. "
            f"New size: {total_size / (1024 * 1024):.2f} MB."
        )
        if total_size > self.max_size_bytes:
            logger.info(
                "The current run's previews alone exceed the cache limit; they are kept because "
                "the dashboard needs them."
            )
