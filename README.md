# Local AI Culling

Local AI Culling is an open-source, cross-platform, privacy-first AI-assisted image culling application built specifically for photographers. It analyzes your shoots, groups bursts, detects duplicates, evaluates objective defect checks (relative central-crop blur, extreme under/overexposure, and single-face closed eyes), and separates clear defects into `REJECT` while leaving candidate photos in `REVIEW` for your final selection in Adobe Lightroom, the local dashboard, or your preferred editor.

The pipeline analyzes all images and runs its AI models locally on your own hardware after a one-time download of two permissive-licensed face models (`face_detection_yunet_2023mar.onnx` and `face_landmarker.task`), eliminating subscription fees and keeping your photos on disk. See [Privacy and network](#privacy-and-network) for details on MediaPipe's built-in Clearcut telemetry attempt and how to block network access strictly.

## Platform & Hardware Support

Local AI Culling is engineered with a single, unified codebase that runs seamlessly across platforms with automatic, platform-neutral hardware acceleration:

| Operating System | Architecture | Hardware Acceleration | Runtime Fallback |
| :--- | :--- | :--- | :--- |
| **Windows** | `x86_64` | NVIDIA CUDA (where available) | Universal CPU |
| **macOS** | Apple Silicon (`arm64`) / Intel | Apple Metal / MPS (Metal Performance Shaders) | ARM NEON / CPU |
| **Linux** | `x86_64` / `arm64` | NVIDIA CUDA (where available) | Universal CPU |

---

## Features

- **Duplicate & Burst Grouping**: Groups visually similar photos taken within 10 seconds into burst stacks (`Duplicate Group`, `Burst Size`) for fast side-by-side review in the dashboard.
- **Safe Defect Rejection (`REJECT` / `REVIEW`)**: Never discards borderline or stylistic shots using hard-coded technical scores. The blur check uses a deliberately conservative "soft everywhere" rule (`crop_sharpness` in the central 50% crop and `tile_p90_sharpness` across an 8x8 tile grid must *both* drop below `0.20` of the local capture-order median), which typically rejects 0 to 5 percent of a shoot alongside extreme brightness (`< 12` or `> 245`) and single-face non-smiling closed eyes. Automated `KEEP` and automated best-frame selection are intentionally not used.
- **High-Resolution Face & Expression Analysis**: Uses OpenCV YuNet face detection on orientation-corrected originals (or cached RAW previews) paired with upscaled MediaPipe FaceLandmarker blendshapes (`smile_mean`, `blink_max`, `jaw_open_mean`, `eye_squint_mean`, `gaze_offset_mean`, `brow_raise_mean`) to protect natural smiles and group shots from false blink rejects.
- **Image Editability Engine**: Simulates shadow and highlight recovery on the preview and surfaces editability metadata in the export/dashboard.
- **Photographer Feedback Dashboard**: A local web interface with burst strips, keyboard culling shortcuts (`K` / `V` / `R` / `A`), and Scene Intelligence face overlays to inspect why a photo was flagged.
- **Hardlink Export Engine**: Instantly creates organized output folders (`KEEP/`, `REVIEW/`, `REJECT/`) using zero-byte storage hardlinks across Windows drives and POSIX filesystem devices. The original files are never duplicated or modified.
- **Explainable Decisions**: Every `REJECT` photo includes a plain-language reason (`Much softer than neighbouring shots`, `Nearly black frame`, `Nearly white frame`, `Eyes closed`).

## Screenshot Gallery

### Dashboard Overview (Browser Mode)
![Dashboard Overview](docs/screenshots/browser_mode.png)

### Scene Intelligence (Inspector Mode)
![Scene Intelligence](docs/screenshots/inspector_mode.png)

### KEEP Folder View
![Keep View](docs/screenshots/keep_view.png)

### REVIEW Folder View
![Review View](docs/screenshots/review_view.png)

### REJECT Folder View
![Reject View](docs/screenshots/reject_view.png)

### Hardlinked Export Structure
![Export Structure](docs/screenshots/export_structure.png)
```text
output/
├── KEEP/
├── REVIEW/
├── REJECT/
├── final_export.csv
└── session.json
```

---

## Architecture

Local AI Culling operates as a highly modular pipeline. 

```mermaid
graph TD
    A[Image Ingestion] --> B[Preview & Crop Quality]
    B --> C[YuNet + MediaPipe Faces]
    C --> D[Duplicate & Burst Grouping]
    D --> E[Safe-Reject Rules]
    E --> F[Metadata & Profiling]
    F --> G[Export Engine]
    G --> H[Feedback Dashboard]
```

### Session Management
The dashboard includes an automated Session Management engine. When the pipeline processes a new directory, it generates a deterministic `session.json` based on the dataset name and filenames. When the feedback dashboard launches, it compares this session against previous feedback files. If it detects a new photography assignment, it safely archives the older feedback to prevent data collisions, ensuring that photographers can seamlessly review multiple consecutive shoots without manual cleanup.

## Installation

### Prerequisites
- **Python**: 3.11 recommended (Python 3.10+ supported).
- **Storage**: SSD highly recommended for fast preview reading and zero-byte hardlink exports.

### Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/codeby-arsb/local-ai-culling.git
   cd local-ai-culling
   ```

2. **Create a virtual environment:**
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Model Placement:**
   Models will download automatically on first run into `models/`. For a fully offline workflow from the start, manually download and place the required model files into the `models/` directory (or the project root):
   - `models/face_detection_yunet_2023mar.onnx` (OpenCV Zoo YuNet face detector, MIT; download from `https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx`)
   - `models/face_landmarker.task` (MediaPipe FaceLandmarker model, Apache-2.0; download from `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`)

## Usage

### 1. Running the Pipeline
Run the culling engine on a folder of photographs:

```bash
python main.py -i path/to/your/photos -o output
```
This will analyze the photos and separate clear defects into `REJECT` while placing the rest in `REVIEW` (`KEEP` remains empty until you pick images in the dashboard).

### 2. Launching the Dashboard
To review the results visually:

```bash
python run_dashboard.py
```
Open your browser to `http://localhost:8000` (or specify a custom port with `--port`, e.g., `python run_dashboard.py --port 8080`).

### 3. Rank by your favourites (experimental)
After reviewing a shoot, you can train a lightweight per-shoot linear model on a few of your picks to bring similar `REVIEW` photos toward the top:

```bash
python -m culler.ranking --output output --picks picks.txt --out output/ranking.csv
```

- `picks.txt` is a plain text file with one filename per line.
- Requires at least **8 picks** (**16 recommended**) and at least **20 non-burst-mate negative photos**.
- **Reorders only, never rejects**: `rank` covers `REVIEW` photos only (`1` = most like the picks). `ranking.csv` lists `REVIEW` photos in rank order first, followed by `REJECT` photos (which keep a score and their `REJECT` classification, with an empty `rank`). Non-pick photos sharing a burst with a pick remain ranked and retain `in_pick_burst = True`.
- **Honest results from two shoots**:
  - On one shoot (`42` keeps), about half of the remaining keeps landed in the top 30% of the ranking after 8 to 16 picks (chance would be 30%).
  - On the second shoot (`38` keeps), there was no clear gain over a simple sharpness baseline.
  - Automated best-frame selection inside a burst performed no better than random chance and has been removed.

---

## Project Structure

- `src/culler/ai/`: Core AI and culling modules (`sharpness`, `faces`, `face_eye` blendshapes, `editability`, `duplicates`, `classification`, plus inactive v1 scoring modules).
- `src/culler/engine/`: System engine (pipeline orchestration, configuration loading, caching).
- `src/culler/engine/io/`: File ingestion, JSON/CSV exports, visual export, and preview generation.
- `src/culler/engine/analysis/`: Profiling and metadata utilities.
- `src/culler/dashboard/`: Local web dashboard interface (`feedback_server.py`) and HTML templates.
- `tests/`: Smoke tests and module linkage tests.
- `docs/`: System documentation, phase plans, and architectural walk-throughs.
- `models/`: Directory for required machine learning weights (`.onnx`, `.task`).
- `output/`: Default directory for hardlinked output and runtime metadata.

---

## Configuration

Runtime behavior is configured via `config.yml`. Legacy keys from v1 config files (such as `confidence:`) are tolerated and ignored without error.

### Configurable Settings (`config.yml`):
- **`rules`**:
  - `sharpness_ratio` (default: `0.20`): Deliberately conservative "soft everywhere" threshold that typically rejects 0 to 5 percent of a shoot. A photo is rejected only when *both* its central 50% crop sharpness ratio (`crop_sharpness / local_median`) and its 8x8 tile 90th-percentile sharpness ratio (`tile_p90_sharpness / local_median`) fall below this fraction.
  - `sharpness_window` (default: `41`): Capture-ordered neighbourhood size (20 before and 20 after, including the photo itself).
  - `brightness_min` (default: `12`) / `brightness_max` (default: `245`): Reject nearly black or nearly white frames.
- **`faces`**:
  - `detector_score` (default: `0.7`): YuNet face confidence cutoff.
  - `max_side` (default: `3000`): Maximum image side (px) for YuNet inference before scaling detections back to original coordinates.
- **`expression`**:
  - `closed_threshold` (default: `0.6`): Blink score threshold used for single-face label metadata (`analyze_blendshapes`).
  - `closed_mean_threshold` (default: `0.6`) & `closed_min_threshold` (default: `0.5`): Single-face closed-eyes reject rule thresholds (`mean(blink_left, blink_right) >= 0.6` and `min(blink_left, blink_right) >= 0.5`, with `smile < 0.4`).
  - `mid_blink_threshold` (default: `0.35`): Threshold above which eyes are flagged as Mid Blink.
  - `mid_blink_threshold_when_smiling` (default: `0.5`): Relaxed threshold when the subject is smiling (smile score > 0.4) to avoid penalizing natural laughter and squinting.
- **`export.mode`**: Choose between `hardlink` (default, zero extra storage) or `copy`.
- **`modules`**: Toggle for enabling/disabling `eye_state`.

---

## Privacy and network

- **One-time model download**: `models/face_detection_yunet_2023mar.onnx` and `models/face_landmarker.task` are downloaded once into `models/`. After those files exist locally, the pipeline runs and gives identical classification and feature results with network access completely blocked.
- **MediaPipe Clearcut telemetry**: MediaPipe's native shared library includes an analytics component (Clearcut) that may periodically attempt to send usage statistics; there is no setting or environment variable in the MediaPipe Task API to turn it off. We inspected its compiled message schema (session, platform, latency, and invocation-count fields), though we did not verify packet payloads beyond our runtime network observations.
- **Runtime observation**: During a full 720-photo run sampled every 5 seconds with `lsof -nP -i` across the process tree, no open remote host or port was observed (short-lived sockets opening and closing between 5-second polls cannot be seen by `lsof`), while `nettop` recorded `4,862` bytes out and `5,520` bytes in on the pipeline worker process (`nettop` does not expose remote hosts or payloads). On a 400-photo subset run with network blocked, the run completed identically to an online run and MediaPipe logged Clearcut upload failures (`Failed to send to clearcut: INTERNAL: ...`).
- **Strictly offline execution**: To guarantee zero outbound traffic, run the pipeline with OS-level network blocking—for example on macOS with `sandbox-exec`:
  ```bash
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python main.py -i path/to/your/photos -o output
  ```
  On other platforms (or system-wide on macOS), block outbound network access for the Python environment using your OS or local firewall.

---

## Documentation

For a deeper dive into the engineering and design philosophy behind Local AI Culling, see:
- [Implementation Walkthrough](docs/phases/Walkthrough.md)
- [Architecture Proposal](docs/architecture/Architecture.md)
- [Validation Reports](docs/validation/Validation_Report.md)
- [Known Limitations](docs/KNOWN_LIMITATIONS.md)

---

## Roadmap

Check out the [ROADMAP.md](docs/ROADMAP.md) for a summary of completed milestones (like Expression Intelligence and the Editability Engine) and a look at our future goals.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
