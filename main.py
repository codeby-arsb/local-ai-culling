import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Add src to path
src_path = str(Path(__file__).parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from culler.ai.classification import classify_records  # noqa: E402
from culler.ai.duplicates import group_duplicates  # noqa: E402
from culler.ai.editability import editability_analysis_module  # noqa: E402
from culler.ai.faces import faces_analysis_module  # noqa: E402
from culler.ai.sharpness import preview_quality_module  # noqa: E402
from culler.engine.analysis.metadata import export_metadata  # noqa: E402
from culler.engine.cache import CacheManager  # noqa: E402
from culler.engine.config import AppConfig  # noqa: E402
from culler.engine.io.export import run_final_export  # noqa: E402
from culler.engine.io.ingestion import ingest_folder  # noqa: E402
from culler.engine.io.preview import (  # noqa: E402
    preview_generation_module,
    write_preview_index,
)
from culler.engine.pipeline import Pipeline  # noqa: E402


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def print_banner():
    try:
        with open(Path(__file__).parent / "VERSION", "r", encoding="utf-8") as f:
            version = f.read().strip()
    except FileNotFoundError:
        version = "Unknown"
    print("========================================")
    print(" Local AI Culling")
    print(f" Version {version}")
    print("========================================\n")


def main():
    print_banner()
    setup_logging()
    logger = logging.getLogger("CullingApp")

    AppConfig.load("config.yml")

    parser = argparse.ArgumentParser(
        description="Local AI Photographer Assistant (v2 Engine)"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Input directory containing photos",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output directory for analysis results and previews",
    )
    parser.add_argument(
        "--profile", action="store_true", help="Run the dataset profiler after analysis"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists() or not input_path.is_dir():
        logger.error(
            f"Input directory does not exist or is not a directory: {input_path}"
        )
        sys.exit(1)

    output_path.mkdir(parents=True, exist_ok=True)
    cache_dir = output_path / ".internal" / "previews"
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting photo analysis (v2 engine)")
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_path}")

    total_start = time.perf_counter()
    stage_timings = {}

    t0 = time.perf_counter()
    records = ingest_folder(input_path)
    stage_timings["Ingestion"] = time.perf_counter() - t0
    logger.info(f"Initiated processing for {len(records)} records.")

    pipeline = Pipeline()
    pipeline.add_module(preview_generation_module(cache_dir))
    pipeline.add_module(preview_quality_module())
    pipeline.add_module(editability_analysis_module())
    pipeline.add_module(faces_analysis_module())

    t0 = time.perf_counter()
    processed_records = pipeline.process_batch(records)
    stage_timings["PipelineBatchTotal"] = time.perf_counter() - t0
    for mod_name, mod_dt in pipeline.module_timings.items():
        stage_timings[mod_name] = mod_dt

    t0 = time.perf_counter()
    processed_records = group_duplicates(processed_records)
    stage_timings["DuplicateDetection"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    processed_records = classify_records(processed_records)
    stage_timings["Classification"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    write_preview_index(processed_records, cache_dir.parent)
    CacheManager(cache_dir, max_size_mb=500.0).enforce_limits(
        protected=[r.preview_path for r in processed_records]
    )
    stage_timings["CacheManagement"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    logger.info("Generating Scene Intelligence metadata...")
    export_metadata(processed_records, str(output_path))
    stage_timings["MetadataExport"] = time.perf_counter() - t0

    if args.profile:
        from culler.engine.analysis.profiler import generate_profiling_report
        from culler.engine.io.visual_export import generate_visual_exports

        t0 = time.perf_counter()
        generate_profiling_report(processed_records, output_path)
        stage_timings["ProfilingReport"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        generate_visual_exports(processed_records, output_path)
        stage_timings["VisualExport"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    run_final_export(processed_records, output_path)
    stage_timings["FinalExport"] = time.perf_counter() - t0

    total_elapsed = time.perf_counter() - total_start
    stage_timings["Total"] = total_elapsed

    n_photos = max(1, len(processed_records))
    logger.info(
        f"Stage timings ({len(processed_records)} photos, total {total_elapsed:.2f}s, {total_elapsed / n_photos:.3f}s/photo):"
    )
    for stage, sec in stage_timings.items():
        logger.info(f"  {stage}: {sec:.3f}s ({sec / n_photos:.4f}s/photo)")

    if args.profile:
        timing_path = output_path / "profiling" / "timings.json"
        timing_payload = {
            "num_photos": len(processed_records),
            "stages_sec": stage_timings,
            "stages_sec_per_photo": {
                k: v / n_photos for k, v in stage_timings.items()
            },
        }
        timing_path.write_text(
            json.dumps(timing_payload, indent=2), encoding="utf-8"
        )

    logger.info("Analysis complete.")


if __name__ == "__main__":
    main()
