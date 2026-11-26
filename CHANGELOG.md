# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Dashboard "Rank by my picks (experimental)" & Reject Reasons**: Added read-only `POST /api/rank` in `src/culler/dashboard/feedback_server.py` (requiring at least 8 latest `KEEP` decisions, ranking undecided `REVIEW` photos via `culler.ranking.personalize` without altering `REJECT` or decided photos), plus an opt-in review toolbar button, dismissible accuracy-note banner, `"Back to capture order"` control, and visible `REJECT` reason labels in both the thumbnail grid and Inspector sidebar (`src/culler/dashboard/templates/index.html`).
- **8x8 Tile Sharpness Metric (`tile_p90_sharpness`)**: Added `compute_tile_p90_sharpness` in `src/culler/ai/sharpness.py` (90th percentile of per-tile Laplacian variance across an 8x8 tile grid with integer boundaries via `numpy.linspace`) and stored `tile_p90_sharpness` on `ImageRecord`, metadata JSON files, and profiling CSVs.
- **Ingestion Dotfile Skipping & Summary Logging**: `ingest_folder` now skips hidden dotfiles (`name.startswith(".")`, covering `.DS_Store` and AppleDouble `._*` files) and logs an INFO summary of skipped files grouped by extension.
- **Exam Harness Enhancements (`scripts/lockbox_exam.py`)**: Added `--keeps-ignore-case`, `--dev`, non-image sidecar ignore reporting, multi-page `rejects_sheet_1.jpg..N.jpg` (30 tiles per sheet with both sharpness ratios), REVIEW-only ranking metrics alongside all-non-pick metrics, exact `R1` count/limit phrasing, and 4-decimal `K1`–`K3` reporting.
- **Privacy & Network Documentation**: Documented one-time model downloads, MediaPipe's native Clearcut analytics attempts (and lack of an API opt-out), runtime network observations, and `sandbox-exec` / firewall offline execution instructions in `README.md` and `docs/KNOWN_LIMITATIONS.md`.
- **v2 Safe-Reject Classification**: Replaced heuristic scoring with binary `REJECT` / `REVIEW` outcomes driven by three objective rules: deliberately conservative "soft everywhere" sharpness (`crop_ratio < rules.sharpness_ratio` and `tile_ratio < rules.sharpness_ratio` vs 41-photo local capture-order medians, typically rejecting 0 to 5 percent of a shoot), extreme brightness (`< rules.brightness_min` or `> rules.brightness_max`), and single-face non-smiling closed eyes (`eyes_closed` using `closed_mean_threshold: 0.6` and `closed_min_threshold: 0.5`).
- **High-Resolution Face & Blendshape Pipeline (`src/culler/ai/faces.py`)**: Replaced full-preview face detection with lazy-loaded OpenCV YuNet detection on orientation-corrected originals (capped at `faces.max_side`, cached previews for RAW) followed by upscaled MediaPipe FaceLandmarker crops and per-photo blendshape aggregations (`smile_mean`, `blink_max`, `jaw_open_mean`, `eye_squint_mean`, `gaze_offset_mean`, `brow_raise_mean`, single-face `blink_left`/`blink_right`/`eye_state`).
- **v2 Validation Harness & Tests**: Added `scripts/eval_v2_rules.py` and unit tests in `tests/test_v2_engine.py` and `tests/test_lockbox_exam.py`.
- **Personalized Ranking Module (`culler.ranking`, Experimental)**: Added `src/culler/ranking/` (`personalize.py` + `python -m culler.ranking` CLI) using median imputation, standard scaling, and balanced L2 logistic regression (`C=0.1`) over the 7 face/blendshape summary features (`scikit-learn`), plus `scripts/eval_ranking.py` regression harness and synthetic unit tests (`tests/test_ranking.py`).

### Changed
- **Configuration (`config.yml` & `AppConfig`)**: Updated `rules.sharpness_ratio` default from `0.30` to `0.20` for the "soft everywhere" rule while retaining `rules.sharpness_window: 41` and tolerating legacy v1 config keys without error.
- **Default Pipeline & Exports**: Removed `rank_burst_groups`, `is_best_frame`, `classification_score`, `confidence_score`, and automated `KEEP` assignments while retaining burst grouping (`duplicate_group_id`, `burst_size`) and `KEEP/` export compatibility. Inactive legacy scoring modules (`blur`, `noise`, `exposure`, `composition`) are no longer run in `main.py`.

### Removed
- **YOLO / Subject Scoring**: Completely removed `src/culler/ai/subject.py`, `subject_*` fields, `yolov8n.pt` auto-download logic, and the `ultralytics` dependency from `requirements.txt` and `pyproject.toml`.

## [1.0.1] - 2026-11-21

### Fixed
- **Eye-State Warning Formatting**: Corrected warning generation in `get_human_readable_reasons` to properly match `"Both Eyes Closed"` and `"One Eye Closed"` labels as `"⚠ Eyes Closed"`.
- **Expression-Aware Blink Detection**: Relaxed blink detection threshold when subjects are smiling or laughing to prevent natural squinting from being falsely flagged as Mid Blink.
- **Configurable Expression Thresholds**: Moved blink and closed-eye detection thresholds to `config.yml` under `expression:` with graceful fallbacks.
- **Lazy Model Loading**: Deferred loading and downloading of YOLOv8 and MediaPipe Face Landmarker models until first actual inference, eliminating overhead on module import. Models now default to storing in `models/` instead of the root/working directory.
- **Documentation Accuracy**: Corrected claims regarding composition scoring and rule-of-thirds, accurately describing the experimental horizon-tilt check; clarified hard-coded scoring thresholds vs. configurable settings; and detailed offline model placement.

### Added
- **Raw Blendshape Calibration Export**: Stored raw facial metrics (`blink_left`, `blink_right`, `smile_score`, `jaw_open`) in face boxes and exported them to JSON metadata for threshold calibration.
- **Unit & Regression Tests**: Added test suite covering lazy loading, blendshape expression states, squint detection, and human-readable reason formatting.
- **Configurable Dashboard Port**: Added `--port` (`-p`) option to `run_dashboard.py` with default port `8000`.

## [1.0.0] - 2026-07-14

Version 1.0.0 represents the consolidation of all internal development phases (Phases 1 through 8) into the first public-quality Release Candidate. The software has evolved from a proof-of-concept into a robust, production-ready tool.

### Added
- **Core Culling Engine**: Complete offline pipeline for evaluating technical quality (blur, noise, focus).
- **Duplicate Detection**: Grouping visually identical frames.
- **Burst Ranking**: Automatically identifying high-speed sequences and extracting the single best frame.
- **Expression Intelligence (Phase 6D)**: Semantic facial evaluation detecting blinks, awkward mouth shapes, and occlusion without penalizing subjective artistic expressions (e.g., smiling vs. neutral).
- **Image Editability Engine (Phase 6C)**: Simulation of shadow/highlight recovery on RAW previews to penalize underlying color degradation and noise, ensuring only highly-editable photos are recommended.
- **Scene Intelligence**: Context-aware evaluations recognizing environments like weddings or low-light portraits.
- **Photographer Feedback Dashboard**: A fully local web interface for interactive review and validation of AI decisions.
- **Hardlink Export Engine (Phase 7)**: Zero-byte storage hardlinking that instantly builds `KEEP`, `REVIEW`, and `REJECT` folders without copying or moving the original RAW files.
- **Explainable Decisions**: Transparent metadata tagging allowing users to see exactly why the pipeline classified a photo into its respective category.

### Changed
- **Pipeline Architecture**: Transitioned to a transient image caching model to eliminate redundant disk reads across independent analysis modules, reducing disk I/O by 71% (Phase 8).
- **Documentation**: Completely overhauled project documentation, architecture diagrams, and contribution guidelines for public release.
- **Rule-Based Classification**: Calibrated to a "penalty-only" philosophy for complex features like Editability and Expression, ensuring the AI strictly flags objective technical flaws rather than replacing the photographer's subjective artistic judgment.

### Removed
- **Legacy Code**: Removed outdated EAR (Eye Aspect Ratio) implementations, experimental recovery algorithms, and unused dashboard API endpoints.
- **Silent Failures**: Stripped out silent exception handlers in favor of structured error logging and robust fallbacks to `REVIEW` state.
