import sys
import threading
import webbrowser
from pathlib import Path

# Add src to path
src_path = str(Path(__file__).parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from culler.dashboard.feedback_server import run_server  # noqa: E402
from culler.engine.config import AppConfig  # noqa: E402
import argparse  # noqa: E402


def print_banner():
    try:
        with open(Path(__file__).parent / "VERSION", "r") as f:
            version = f.read().strip()
    except FileNotFoundError:
        version = "Unknown"
    print("========================================")
    print(" Local AI Culling Dashboard")
    print(f" Version {version}")
    print("========================================\n")


if __name__ == "__main__":
    print_banner()
    parser = argparse.ArgumentParser(
        description="Run the Image Culling Feedback Dashboard"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Open the shoot in this output folder. Without it, the home page opens in your browser",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8000,
        help="Port to run the dashboard on (default: 8000)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else None
    if output_dir is not None and not output_dir.exists():
        print(f"Error: {output_dir}/ directory not found. Start without --output to choose your photos.")
        sys.exit(1)

    AppConfig.load(str(Path(__file__).resolve().parent / "config.yml"))
    url = f"http://localhost:{args.port}"
    print(f"Open {url if output_dir is None else url + '/cull'} in your browser.")
    print("Keep this window open while you use it. Press Ctrl+C to stop.", flush=True)
    if output_dir is None:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    run_server(output_dir=output_dir, port=args.port)
