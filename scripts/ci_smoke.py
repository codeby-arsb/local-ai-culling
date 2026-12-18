"""Cross-platform synthetic-image CI smoke check for Local AI Culling."""

import argparse
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH = 1600
HEIGHT = 1067
DASHBOARD_PORT = 8013
EXIF_DATETIME = 0x0132
EXIF_IFD_POINTER = 0x8769
EXIF_DATETIME_ORIGINAL = 0x9003


def _build_exif_bytes(capture_dt: datetime) -> bytes:
    """Build JPEG EXIF bytes with DateTime and DateTimeOriginal set."""
    ts = capture_dt.strftime("%Y:%m:%d %H:%M:%S")
    exif = Image.Exif()
    exif[EXIF_DATETIME] = ts
    exif_ifd = exif.get_ifd(EXIF_IFD_POINTER)
    exif_ifd[EXIF_DATETIME_ORIGINAL] = ts
    return exif.tobytes()


def _make_textured_base(rng: np.random.Generator, tint: int) -> Image.Image:
    """Create a 1600x1067 textured, gradient-lit image with sharp shapes."""
    x = np.linspace(45, 200, WIDTH, dtype=np.float32)[None, :, None]
    y = np.linspace(55, 180, HEIGHT, dtype=np.float32)[:, None, None]
    grad = 0.5 * x + 0.5 * y

    # Fine high-frequency grain plus coarse variation so 8x8 tiles stay textured
    noise = rng.normal(0.0, 26.0, size=(HEIGHT, WIDTH, 3)).astype(np.float32)
    arr = grad + noise
    arr[:, :, 0] = arr[:, :, 0] + tint
    arr[:, :, 2] = arr[:, :, 2] - tint * 0.5
    arr = np.clip(arr, 15, 240).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    for col in range(80, WIDTH, 160):
        draw.rectangle([col, 120, col + 60, HEIGHT - 120], outline=(235, 235, 235), width=4)
    for row in range(100, HEIGHT, 180):
        draw.line([(60, row), (WIDTH - 60, row)], fill=(25, 25, 25), width=3)
    draw.ellipse([600, 330, 1000, 730], outline=(245, 240, 210), width=6)
    return img


def generate_synthetic_shoot(photos_dir: Path) -> None:
    """Generate 6 synthetic JPEGs with capture times 30 seconds apart."""
    photos_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base_dt = datetime(2026, 1, 1, 12, 0, 0)

    specs = [
        ("example_001.jpg", "sharp", 0),
        ("example_002.jpg", "sharp", 12),
        ("example_003.jpg", "sharp", -12),
        ("example_004.jpg", "sharp", 6),
        ("example_005.jpg", "black", 0),
        ("example_006.jpg", "blur", 0),
    ]

    for idx, (filename, kind, tint) in enumerate(specs):
        capture_dt = base_dt + timedelta(seconds=30 * idx)
        exif_bytes = _build_exif_bytes(capture_dt)

        if kind == "sharp":
            img = _make_textured_base(rng, tint)
        elif kind == "black":
            dark = rng.integers(0, 6, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)
            mean_val = float(dark.mean())
            if mean_val >= 8.0:
                raise AssertionError(f"Expected dark mean < 8, got {mean_val:.2f}")
            img = Image.fromarray(dark, mode="RGB")
        elif kind == "blur":
            sharp = _make_textured_base(rng, tint)
            img = sharp.filter(ImageFilter.GaussianBlur(radius=22))
        else:
            raise ValueError(f"Unknown synthetic kind: {kind}")

        img.save(photos_dir / filename, format="JPEG", quality=92, exif=exif_bytes)


def _tail_text(path: Path, max_lines: int = 40) -> str:
    if not path.exists():
        return "(log file not found)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def verify_export_csv(csv_path: Path) -> None:
    """Validate final_export.csv contents against expected pipeline rules."""
    if not csv_path.exists():
        raise AssertionError(f"Missing export CSV: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 6:
        raise AssertionError(f"Expected 6 rows in {csv_path}, found {len(rows)}")

    by_name = {row["Filename"]: row for row in rows}
    if len(by_name) != 6:
        raise AssertionError(f"Expected 6 distinct filenames, got {sorted(by_name)}")

    for name, row in sorted(by_name.items()):
        decision = row["Decision"]
        if decision not in {"REVIEW", "REJECT"}:
            raise AssertionError(f"Unexpected decision for {name}: {decision!r}")

    black_row = by_name["example_005.jpg"]
    if black_row["Decision"] != "REJECT":
        raise AssertionError(
            f"Expected example_005.jpg Decision=REJECT, got {black_row['Decision']!r}"
        )
    if "black" not in black_row["Reasons"].lower():
        raise AssertionError(
            f"Expected 'black' in example_005.jpg Reasons, got {black_row['Reasons']!r}"
        )

    for idx in range(1, 5):
        name = f"example_{idx:03d}.jpg"
        row = by_name[name]
        if row["Decision"] != "REVIEW":
            raise AssertionError(
                f"Expected {name} Decision=REVIEW, got {row['Decision']!r} (Reasons={row['Reasons']!r})"
            )

    blur_row = by_name["example_006.jpg"]
    print(
        f"[INFO] Blurred image example_006.jpg -> Decision={blur_row['Decision']} "
        f"Reasons={ascii(blur_row['Reasons'])}"
    )


def verify_dashboard(repo_root: Path, output_dir: Path, log_path: Path) -> None:
    """Start run_dashboard.py, check / and /api/images via urllib, and stop cleanly."""
    cmd = [
        sys.executable,
        str(repo_root / "run_dashboard.py"),
        "--output",
        str(output_dir),
        "--port",
        str(DASHBOARD_PORT),
    ]
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    # Keep the smoke run's taste library next to its output, not in the home folder.
    env = {**os.environ, "CULLER_TASTE_DIR": str(output_dir / "taste_library")}
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        base_url = f"http://127.0.0.1:{DASHBOARD_PORT}"
        deadline = time.monotonic() + 30.0
        last_err = None

        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"Dashboard exited early with code {proc.returncode}"
                )
            try:
                with urllib.request.urlopen(f"{base_url}/", timeout=3.0) as resp:
                    if resp.status != 200:
                        raise AssertionError(f"GET / returned HTTP {resp.status}")
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                last_err = exc
                time.sleep(0.5)
        else:
            raise TimeoutError(
                f"Dashboard did not become ready within 30s (last error: {last_err})"
            )

        with urllib.request.urlopen(f"{base_url}/api/images", timeout=5.0) as resp:
            if resp.status != 200:
                raise AssertionError(f"GET /api/images returned HTTP {resp.status}")
            payload = json.loads(resp.read().decode("utf-8"))

        images = payload.get("images", [])
        if len(images) != 6:
            raise AssertionError(
                f"Expected 6 images from /api/images, got {len(images)}"
            )
        print(
            "[INFO] Dashboard smoke passed: GET / -> 200, GET /api/images -> 200 (6 images)"
        )
    except Exception:
        print("=== Dashboard log tail ===")
        log_file.flush()
        print(_tail_text(log_path))
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run cross-platform synthetic CI smoke test."
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Temporary working directory for synthetic photos and output",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    work_dir = args.work_dir.resolve()
    photos_dir = work_dir / "photos"
    output_dir = work_dir / "output"
    dash_log = work_dir / "dashboard.log"

    work_dir.mkdir(parents=True, exist_ok=True)
    generate_synthetic_shoot(photos_dir)

    cmd = [
        sys.executable,
        str(repo_root / "main.py"),
        "-i",
        str(photos_dir),
        "-o",
        str(output_dir),
        "--profile",
    ]
    print(f"[INFO] Running pipeline: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        cwd=str(repo_root),
        timeout=900,
        check=False,
    )
    if result.returncode != 0:
        print(f"[FAIL] main.py exited with code {result.returncode}")
        return 1

    verify_export_csv(output_dir / "final_export.csv")
    verify_dashboard(repo_root, output_dir, dash_log)
    print("[PASS] CI smoke test completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
