# Local AI Culling

Local AI Culling is an open-source, cross-platform, privacy-first AI-assisted image culling application built specifically for professional photographers. It analyzes your raw photo shoots, groups bursts, detects duplicates, evaluates technical quality (focus, noise, expressions, experimental horizon tilt), and automatically organizes your images into `KEEP`, `REVIEW`, and `REJECT` folders so you can immediately begin editing your best work in Adobe Lightroom or your preferred editor.

The pipeline runs fully offline on your own local hardware after an initial one-time download of two model files (`yolov8n.pt` and `face_landmarker.task`), ensuring total client privacy and eliminating subscription fees.

## Platform & Hardware Support

Local AI Culling is engineered with a single, unified codebase that runs seamlessly across platforms with automatic, platform-neutral hardware acceleration:

| Operating System | Architecture | Hardware Acceleration | Runtime Fallback |
| :--- | :--- | :--- | :--- |
| **Windows** | `x86_64` | NVIDIA CUDA (where available) | Universal CPU |
| **macOS** | Apple Silicon (`arm64`) / Intel | Apple Metal / MPS (Metal Performance Shaders) | ARM NEON / CPU |
| **Linux** | `x86_64` / `arm64` | NVIDIA CUDA (where available) | Universal CPU |

---

## Features

- **Duplicate Detection**: Groups visually identical photos taken moments apart.
- **Burst Detection & Ranking**: Identifies high-speed bursts and automatically selects the single best frame.
- **Intelligent Classification**: Sorts images into `KEEP`, `REVIEW`, and `REJECT` based on rule-based quality evaluation.
- **Expression Intelligence**: Understands facial semantics (e.g., closed eyes, blinking, awkward mouth shapes) to avoid penalizing natural smiles and laughing while flagging ruined shots.
- **Image Editability Engine**: Simulates shadow and highlight recovery on the raw preview to estimate real-world editability (penalizing noise and color degradation).
- **Scene Intelligence**: Detects environmental and subject context (e.g., weddings, portraits, low-light).
- **Horizon Tilt Check (Experimental)**: Evaluates horizontal horizon alignment; defaults to a neutral score when no horizon is detected and does not affect KEEP/REVIEW/REJECT decisions.
- **Photographer Feedback Dashboard**: A local web interface to review decisions and understand exactly *why* the AI made a decision.
- **Hardlink Export Engine**: Instantly creates organized output folders using zero-byte storage hardlinks across Windows drives and POSIX filesystem devices. The original files are never duplicated or modified.
- **Explainable Decisions**: Transparent scoring. No black-box AI magic—you can see exactly why a photo was rejected.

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
    A[Image Ingestion] --> B[Technical Analysis]
    B --> C[Duplicate Detection]
    C --> D[Burst Ranking]
    D --> E[Classification]
    E --> F[Scene Intelligence]
    F --> G[Export Engine]
    G --> H[Feedback Dashboard]
    
    subgraph TA [Technical Analysis]
    B1(Blur & Focus)
    B2(Horizon Tilt - Experimental)
    B3(Subject Quality)
    B4(Face & Eye State)
    B5(Editability Engine)
    end
    B -.-> TA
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
   - `models/yolov8n.pt` (Ultralytics YOLOv8 nano model)
   - `models/face_landmarker.task` (MediaPipe FaceLandmarker model; download from `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`)

## Usage

### 1. Running the Pipeline
Run the culling engine on a folder of photographs:

```bash
python main.py -i path/to/your/photos -o output
```
This will analyze the photos and create the final `KEEP`, `REVIEW`, and `REJECT` folders via hardlinks.

### 2. Launching the Dashboard
To review the results visually:

```bash
python run_dashboard.py
```
Open your browser to `http://localhost:8000` (or specify a custom port with `--port`, e.g., `python run_dashboard.py --port 8080`).

---

## Project Structure

- `src/culler/ai/`: Core AI and scoring models (blur, composition, face/eye, editability, duplicate detection).
- `src/culler/engine/`: System engine (pipeline orchestration, configuration loading, caching).
- `src/culler/engine/io/`: File ingestion, JSON/CSV exports, visual export, and preview generation.
- `src/culler/engine/analysis/`: Profiling and metadata utilities.
- `src/culler/dashboard/`: Local web dashboard interface (`feedback_server.py`) and HTML templates.
- `tests/`: Smoke tests and module linkage tests.
- `docs/`: System documentation, phase plans, and architectural walk-throughs.
- `models/`: Directory for required machine learning weights (`.pt`, `.task`).
- `output/`: Default directory for hardlinked output and runtime metadata.

---

## Configuration

Runtime behavior is configured via `config.yml`.

> **Note on Classification Scoring**: The core classification scoring thresholds (REJECT below 40.0, KEEP at 60.0 and above) and penalty weights are currently hard-coded in `src/culler/ai/classification.py`. Full user-customizable scoring weights and thresholds are planned for v1.1.

### Configurable Settings (`config.yml`):
- **`expression`**:
  - `closed_threshold` (default: 0.6): Blink score threshold above which eyes are classified as closed.
  - `mid_blink_threshold` (default: 0.35): Threshold above which eyes are flagged as Mid Blink.
  - `mid_blink_threshold_when_smiling` (default: 0.5): Relaxed threshold when the subject is smiling (smile score > 0.4) to avoid penalizing natural laughter and squinting.
- **`confidence`**: Sigmoid calibration parameters (`midpoint_keep: 60`, `midpoint_reject: 40`, `steepness: 0.11`, `burst_cap: 55`).
- **`export.mode`**: Choose between `hardlink` (default, zero extra storage) or `copy`.
- **`modules`**: Toggles for enabling/disabling individual analysis modules (`confidence_engine`, `eye_state`, `semantic_composition`).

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
