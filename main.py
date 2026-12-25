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

from culler.ai.aesthetic import score_records  # noqa: E402
from culler.ai.classification import classify_records  # noqa: E402
from culler.ai.duplicates import group_duplicates  # noqa: E402
from culler.ai.emotion import score_shoot  # noqa: E402
from culler.engine.analysis.metadata import export_metadata  # noqa: E402
from culler.engine.cache import CacheManager  # noqa: E402
from culler.engine.config import AppConfig  # noqa: E402
from culler.engine.io.export import run_final_export  # noqa: E402
from culler.engine.io.ingestion import ingest_folder  # noqa: E402
from culler.engine.io.preview import thumbnail_path_for, write_preview_index  # noqa: E402
from culler.engine.pipeline import analyse_records, default_worker_count  # noqa: E402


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

    AppConfig.load(str(Path(__file__).resolve().parent / "config.yml"))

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
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the review dashboard in your browser when the analysis is done",
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Dashboard port for --open (default: 8000)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Photos analysed in parallel (default: {default_worker_count()} on this computer; 1 = one at a time)",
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

    t0 = time.perf_counter()
    processed_records, module_timings = analyse_records(
        records, cache_dir, workers=args.workers
    )
    stage_timings["PipelineBatchTotal"] = time.perf_counter() - t0
    # Per-module times are summed over all worker processes, so together they can
    # exceed PipelineBatchTotal (wall-clock time) when photos are analysed in parallel.
    for mod_name, mod_dt in module_timings.items():
        stage_timings[mod_name] = mod_dt

    t0 = time.perf_counter()
    score_records(processed_records, cache_dir.parent)
    stage_timings["AestheticScore"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    processed_records = group_duplicates(processed_records)
    stage_timings["DuplicateDetection"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    processed_records = classify_records(processed_records)
    stage_timings["Classification"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    write_preview_index(processed_records, cache_dir.parent)
    current_previews = [r.preview_path for r in processed_records if r.preview_path]
    CacheManager(cache_dir, max_size_mb=500.0).enforce_limits(
        protected=current_previews
        + [str(thumbnail_path_for(Path(p))) for p in current_previews]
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

    t0 = time.perf_counter()
    score_shoot(output_path)  # last: it only scores the best photos, and the shoot can already be opened
    stage_timings["EmotionScore"] = time.perf_counter() - t0

    total_elapsed = time.perf_counter() - total_start
    stage_timings["Total"] = total_elapsed

    n_photos = max(1, len(processed_records))
    logger.info(
        f"Stage timings ({len(processed_records)} photos, total {total_elapsed:.2f}s, {total_elapsed / n_photos:.3f}s/photo):"
    )
    logger.info(
        "  (per-step times below PipelineBatchTotal are added up over all worker "
        "processes, so they can be larger than the wall-clock total)"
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

    if args.open:
        import threading
        import webbrowser

        from culler.dashboard.feedback_server import run_server

        url = f"http://localhost:{args.port}/cull"
        logger.info(f"Opening the dashboard at {url} (press Ctrl+C here to stop it)")
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
        run_server(output_dir=output_path, port=args.port)
    else:
        logger.info(
            f"Review the results with: python run_dashboard.py --output {output_path}"
        )


if __name__ == "__main__":
    main()
