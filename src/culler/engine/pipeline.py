import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2

from .config import AppConfig
from .models import ClassificationType, ImageRecord

logger = logging.getLogger(__name__)

Module = Callable[[ImageRecord], ImageRecord]


class Pipeline:
    def __init__(self):
        # A module is just a callable that takes an ImageRecord and returns an ImageRecord
        self.modules: List[Module] = []
        self.module_timings: Dict[str, float] = {}

    def add_module(self, module_func: Module):
        """Adds a processing module to the pipeline."""
        self.modules.append(module_func)

    @staticmethod
    def _module_name(module: Module) -> str:
        return getattr(module, "__name__", module.__class__.__name__)

    def process(self, image_record: ImageRecord) -> ImageRecord:
        """Runs the image record through all modules."""
        logger.debug(f"Processing {image_record.filename}")
        start_t = time.perf_counter()

        for module in self.modules:
            module_name = self._module_name(module)
            m_start = time.perf_counter()
            try:
                image_record = module(image_record)
            except Exception as e:
                logger.error(
                    f"Module '{module_name}' failed on '{image_record.filename}'. Reason: {e}"
                )
                logger.debug(traceback.format_exc())
                image_record.classification = ClassificationType.REVIEW.value
                image_record.classification_reasons.append(
                    f"Pipeline error in {module_name}: {str(e)}"
                )
            finally:
                dt = time.perf_counter() - m_start
                self.module_timings[module_name] = (
                    self.module_timings.get(module_name, 0.0) + dt
                )

        # Release the decoded preview kept in memory between modules
        image_record.image_bgr = None
        image_record.image_gray = None
        image_record.image_original_bgr = None

        image_record.processing_time_ms = (time.perf_counter() - start_t) * 1000.0
        return image_record

    def process_batch(self, image_records: List[ImageRecord]) -> List[ImageRecord]:
        """Processes a batch of records one after another in this process."""
        self.module_timings = {}
        return [self.process(record) for record in image_records]


def default_modules(cache_dir: Path) -> List[Module]:
    """The per-photo analysis steps, in order: preview, sharpness/brightness, faces."""
    from culler.ai.faces import faces_analysis_module
    from culler.ai.sharpness import preview_quality_module
    from culler.engine.io.preview import preview_generation_module

    return [
        preview_generation_module(cache_dir),
        preview_quality_module(),
        faces_analysis_module(),
    ]


def preview_modules(cache_dir: Path) -> List[Module]:
    """Previews and sharpness/brightness only, without the face models."""
    from culler.ai.sharpness import preview_quality_module
    from culler.engine.io.preview import preview_generation_module

    return [preview_generation_module(cache_dir), preview_quality_module()]


def default_worker_count() -> int:
    """
    Half the CPU cores, at most 4. The face detector already uses several cores per
    worker, and on a 10-core Mac more than 3-4 workers made no further difference.
    """
    return max(1, min(4, (os.cpu_count() or 2) // 2))


# --- Worker processes -------------------------------------------------------
# Each worker builds its own pipeline once (loading the face models once) and then
# analyses photos sent to it. Photos are independent of each other at this stage;
# bursts and the reject rules, which compare photos, run afterwards in the main process.

_worker_pipeline: Optional[Pipeline] = None


def _init_worker(
    cache_dir: str,
    config_path: str,
    log_level: int,
    cv_threads: int,
    modules_factory: Callable[[Path], List[Module]],
) -> None:
    global _worker_pipeline
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Share the cores between workers: OpenCV's face detector is itself multithreaded,
    # so one thread per worker would make it the bottleneck.
    cv2.setNumThreads(cv_threads)
    if config_path:
        # The main process already reported which config file it loaded.
        logging.getLogger("culler.engine.config").setLevel(logging.WARNING)
        AppConfig.load(config_path)
    _worker_pipeline = Pipeline()
    for module in modules_factory(Path(cache_dir)):
        _worker_pipeline.add_module(module)


def _analyse_in_worker(record: ImageRecord) -> Tuple[ImageRecord, Dict[str, float]]:
    assert _worker_pipeline is not None
    _worker_pipeline.module_timings = {}
    record = _worker_pipeline.process(record)
    return record, dict(_worker_pipeline.module_timings)


def _log_progress(done: int, total: int, started: float, last_logged: int) -> int:
    step = max(25, total // 20)
    if done == total or done - last_logged >= step:
        elapsed = time.perf_counter() - started
        remaining = elapsed / done * (total - done) if done else 0.0
        logger.info(
            f"Analysed {done}/{total} photos ({elapsed:.0f}s elapsed, about {remaining:.0f}s left)"
        )
        return done
    return last_logged


def analyse_records(
    records: List[ImageRecord],
    cache_dir: Path,
    workers: Optional[int] = None,
    modules_factory: Callable[[Path], List[Module]] = default_modules,
) -> Tuple[List[ImageRecord], Dict[str, float]]:
    """
    Runs the per-photo analysis (default_modules) on every record, in parallel worker
    processes when there are enough photos. Returns the records in their original
    order and the time spent in each module (summed over all workers).
    """
    workers = default_worker_count() if workers is None else max(1, int(workers))
    timings: Dict[str, float] = {}
    total = len(records)
    started = time.perf_counter()
    last_logged = 0

    def add_timings(t: Dict[str, float]) -> None:
        for name, dt in t.items():
            timings[name] = timings.get(name, 0.0) + dt

    results: List[ImageRecord] = []
    if workers > 1 and total >= 2 * workers:
        logger.info(f"Analysing {total} photos with {workers} worker processes")
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context("spawn"),
                initializer=_init_worker,
                initargs=(
                    str(cache_dir),
                    AppConfig.loaded_path,
                    logging.getLogger().getEffectiveLevel(),
                    max(1, (os.cpu_count() or 2) // workers),
                    modules_factory,
                ),
            ) as pool:
                for record, t in pool.map(_analyse_in_worker, records, chunksize=2):
                    results.append(record)
                    add_timings(t)
                    last_logged = _log_progress(len(results), total, started, last_logged)
            return results, timings
        except BrokenProcessPool:
            logger.warning(
                f"A worker process stopped unexpectedly after {len(results)} photos; "
                "analysing the rest one at a time."
            )

    pipeline = Pipeline()
    for module in modules_factory(cache_dir):
        pipeline.add_module(module)
    for record in records[len(results):]:
        results.append(pipeline.process(record))
        last_logged = _log_progress(len(results), total, started, last_logged)
    add_timings(pipeline.module_timings)
    return results, timings
