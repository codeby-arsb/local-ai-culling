# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed
- **One photo per scene**: Good no longer holds several photos of the same scene. Until now a scene counted as several bursts as soon as people moved. Photos within 30 seconds that look alike are now one scene, only the best of them is good, and the others are shown with it. Good is smaller when a shoot has few scenes. Shoots sorted earlier stay as they are until "Sort again".

### Added
- **Candid is not bad**: with the optional expression model, a photo set aside as blurry or with closed eyes is sorted with the others again when it shows a real moment at the right instant. On five newer shoots keeps stuck among the photos set aside fell from 6 to 1, and picks went from 56 keeps and 12 rejects to 57 and 11.
- **Check these**: photos marked blurry that have a face in them come first among the not good ones, so a good one is easy to spot and drag up. Which photos are set aside has not changed.
- **Culling checklist**: the optional expression model also marks each promising photo for a sharp main face, a clear subject, something happening, the worst-looking face, pose, light and framing, weighted by what the photographer kept. On four new shoots keeps rose from 47 to 50 of 101 picks and photos they had rejected fell from 12 to 9.
- **Best frame of a burst**: every frame of the most promising bursts now gets an emotion score, and the best one by that and the usual score is picked (11 of 12 kept frames on the new shoots, 7 before).
- `scripts/keeps_to_csv.py` also lists a folder of rejects.
- **Good and not good first**: a shoot now opens with every photo split in two, a third of them good, instead of asking for a number. Drag photos to correct it, then ask for the best 10, 20 or any number; the photos follow as the number changes. Sorting again keeps your corrections, and dragging a photo teaches only about that photo.
- The shoot list shows a photo of each shoot, and the set page links back to it.
- The Keys button shows the keys without leaving the photos, and after "Use these photos" copying comes first.
- A `keeps.csv` in a keeps folder can stand in for the copied photos. `scripts/keeps_to_csv.py` writes it and reports copies that hold more than the original.
- **Drag and drop** on the set page: drag a photo up to use it or down to take it out, with undo.
- **Optional emotion score** (`culler.ai.emotion`, `requirements-emotion.txt`, Apple silicon only): the PortraitAes model rates how well the people in a photo carry an expression, for the most promising fifth of a shoot (at least 100 photos), and "Pick for me" adds it to its score. On seven shoots 56 of 140 picks were keeps, against 44 without it. The rule was fixed before the test on six shoots and again before a seventh, unused one. `emotion.enabled` switches it.
- **More like this** (`M` while checking picks): the photos of the whole shoot that look most like one photo, to add to the set with a click.
- **Shoot summary** on the start screen: photos of one person, a few people or a group, when they were taken, and which photos were set aside and why.
- **Home page**: `python run_dashboard.py` opens a page to choose a folder of photos, follow or stop the analysis, and go back to earlier shoots. Each shoot is saved in its own folder in `Pictures/Local AI Culling` (`shoots.folder` in `config.yml` or `$CULLER_SHOOTS_DIR`). The grid view moved from `/` to `/grid`.
- **Learn from a folder of keeps** on the culling page, for shoots culled in another app. It first shows how many of the tool's own 20 picks were kept.
- Picks you check in a "Pick for me" set are saved in the taste library: photos used are keeps, picks swapped out are not. Shoots taught from a keeps folder and photos culled by hand are left as they are.
- "Open that folder" after copying photos.
- **Cull by moment** (`/cull`, `culler.cull`): shows each burst as one moment with face close-ups lined up, and keeps a frame with one key press. Includes undo, synchronised full-size zoom (using the JPEG stored in RAW files), saving that survives a stopped server, and a timer for comparing with your usual way. It shows no AI hints: on 258 one-keep bursts they were about as good as a coin flip.
- **Pick for me**: a varied set picked from the whole shoot without culling first; you check only the picks. It ranks by face numbers plus what the photos show, learned from earlier shoots (the taste library now also stores the aesthetic model's description of each photo). On six shoots 42 of 120 picks were keeps, against 23 for random varied picks and 32 for the face numbers alone.
- **Suggest my set**: after culling, say about how many photos you would use and get a varied suggestion (one per burst first, then photos that look different), then swap photos within groups of look-alikes. The set can be copied to `FINAL/` or given stars on its own. Every swap is saved in the output folder so the ranking can learn from it later. On six shoots it covered 194 of 519 kept moments, against 154 for the best scores alone.
- The aesthetic model's description of each photo is saved (about 1.5 KB per photo) and used to find look-alikes.
- **Star ratings**: keepers can be copied to `KEEP/` with 1–5 stars, or rated in place through `.xmp` files next to RAW originals. Originals and other apps' `.xmp` files are never changed.
- Photo metadata now includes the capture time.
- The dashboard refuses requests addressed to any other host name than `localhost` or `127.0.0.1`.
- **Optional aesthetic score** (`culler.ai.aesthetic`, `requirements-aesthetic.txt`): LAION's aesthetic predictor on CLIP ViT-L/14 rates each photo locally (about 0.03 s per photo on an M-series GPU) and "Rank by my picks" uses it relative to the rest of the shoot. On six shoots average AUC rose from 0.56 to 0.60 with no picks and from 0.60 to 0.63 with 16, mostly from one stage event. `python -m culler.ai.aesthetic --output OUT` adds it to earlier shoots; `aesthetic.enabled` switches it.
- **Taste library** (`culler.taste`): dashboard decisions from every shoot are kept in `~/.local-ai-culling/taste.db` (filenames, seven face numbers and decisions; no photos or paths) and "Rank by my picks" trains on earlier shoots as well as this one's picks. With at least 20 earlier keeps it ranks before any pick. Tested on six shoots it beats chance on five but ranks a stage event worse than chance, because taste differs by kind of shoot. `python -m culler.taste import/list/forget` adds already-culled shoots from a keeps folder. Switch off with `taste.enabled: false`.
- **Parallel analysis**: photos are analysed in several worker processes (half the CPU cores, at most 4; `--workers N` to choose). Each photo's original is decoded once and shared by the preview and face steps instead of twice. Classification results are unchanged.
- **`--open`**: `main.py` can open the review dashboard in the browser when the analysis finishes.
- **Grid thumbnails**: small 480-pixel thumbnails next to each preview keep the dashboard grid fast on large shoots.
- Progress messages while analysing ("Analysed 300/1307 photos, about 2 min left").

### Changed
- README rewritten around the home page and "Pick for me", with new screenshots.

### Fixed
- While checking picks, a pick is only shown next to photos of the same scene. Before, every group was filled with up to five of the "closest" photos even when nothing was alike, so you had to choose between unrelated photos. Photos taken more than three minutes apart must look almost identical to count as the same scene.
- A shoot is recognised by its photos after its folder is renamed or the photos are exported at another size. Before, it counted as a new shoot: the tool could pick from it using its own known keeps, and the taste library counted it twice.
- The culling page reads each shoot's photo details once instead of at every step, which was slow on large shoots.
- A page left open on one shoot can no longer save choices to, or show photos of, another shoot opened later. Requests sent by other websites are refused.
- Shoots are named after the folder you choose, not after the subfolder of the first photo.
- Opening the dashboard on a shoot imported from a keeps folder no longer replaces the imported keeps in the taste library with older dashboard decisions.
- Culling times of an earlier shoot no longer count towards a new shoot analysed into the same output folder.
- Re-running on the same output folder no longer empties `KEEP/`.
- Switching the dashboard to a new shoot in the same output folder now archives the previous shoot's decisions. Before, they stayed active: photos with the same filenames were hidden as already reviewed, and old picks fed "Rank by my picks".
- Photos on another drive or on exFAT/FAT32 no longer stop the run at the export step: the folders are skipped with a warning and the results and dashboard still work.
- `config.yml` and the face models are found next to the project even when `main.py` is run from another folder (or from `$CULLER_MODELS_DIR`).
- Image links in the dashboard work for filenames containing `#`, `?` or `%`.
- "Rank by my picks" keeps working on scikit-learn 1.14+, which drops the `C` setting.

### Changed
- Saving a decision in the dashboard appends one line instead of rewriting the whole feedback file; the preview index and photo locations are cached in memory.

### Removed
- The editability score (never validated, shown in red on good photos) and its CSV columns, the "AI Confidence" row, the always-"Unknown" visibility and face-quality rows, and the disabled placeholder layers in the inspector.
- Unused modules `blur.py`, `noise.py`, `exposure.py`, `composition.py`, `editability.py`, the old preview-based face analysis in `face_eye.py`, the empty `utils/` package and the record fields only they used.
- The `seaborn` dependency (the `--profile` charts use matplotlib directly).

## 2.0.0-rc1 — 2026-11-26

### Added
- **YuNet Face Detection & High-Resolution Landmarks (`src/culler/ai/faces.py`)**: Replaced full-preview face detection with lazy-loaded OpenCV YuNet detection on orientation-corrected originals (capped at `faces.max_side`, cached previews for RAW) followed by upscaled MediaPipe FaceLandmarker crops and per-photo blendshape summaries (`smile_mean`, `blink_max`, `jaw_open_mean`, `eye_squint_mean`, `gaze_offset_mean`, `brow_raise_mean`, single-face `blink_left`/`blink_right`/`eye_state`).
- **"Soft Everywhere" Blur Rule & `tile_p90_sharpness` (`src/culler/ai/sharpness.py`, `src/culler/ai/classification.py`)**: Added 8x8 tile 90th-percentile Laplacian variance (`tile_p90_sharpness`) stored on `ImageRecord`, metadata JSON, and profiling CSVs. Blur rejection now requires both central-crop ratio and tile-p90 ratio to drop below `rules.sharpness_ratio` (`0.20` default) relative to their 41-photo local capture-order medians.
- **Single-Face Non-Smiling Eyes-Closed Rule**: Flags single-face frames whose mean/min blink scores exceed thresholds (`closed_mean_threshold: 0.6`, `closed_min_threshold: 0.5`) when not smiling (`smile_mean < 0.4`), never rejecting multi-face photos for blinking.
- **Ingestion Dotfile Filtering & Summary Logging (`src/culler/engine/io/ingestion.py`)**: Skips hidden files whose names start with `.` (covering `.DS_Store` and AppleDouble `._*` files) and logs a single INFO summary of ingested and skipped counts by extension.
- **Dashboard Original-Image Serving, Visible Reject Reasons, & Optional Ranking by Picks (`src/culler/dashboard/`)**: Fixed original JPEG serving (`?mode=original` vs preview fallback for RAW), displayed `REJECT` rule reasons on grid tiles and in the Inspector sidebar, and added read-only `POST /api/rank` plus the opt-in `"Rank by my picks (experimental)"` toolbar button (`"Back to capture order"` restores initial order).
- **Optional Ranking Module (`culler.ranking`) & Scripts**: Added `src/culler/ranking/` (`python -m culler.ranking`), `scripts/eval_v2_rules.py`, `scripts/eval_ranking.py`, and `scripts/lockbox_exam.py` (with `--keeps-ignore-case`, `--dev`, multi-page `rejects_sheet_*.jpg`, and REVIEW-only ranking evaluation).
- **Third-Party Notices & Privacy Documentation**: Added `THIRD_PARTY_NOTICES.md`, expanded `.gitignore` for local outputs, and added the `Privacy and network` section in `README.md` and `docs/KNOWN_LIMITATIONS.md`.
- **Cross-Platform CI Workflow & Smoke Script (`.github/workflows/ci.yml`, `scripts/ci_smoke.py`)**: Added GitHub Actions CI covering installation, `ruff`, `35` unit tests, and an experimental synthetic-image pipeline smoke check across Linux, macOS, and Windows.

### Changed
- **v2 Safe-Reject Classification (`REJECT` / `REVIEW` only)**: Replaced heuristic quality scoring with three clear-defect rejection rules; the engine no longer assigns `KEEP` decisions automatically and preserves bursts solely as `REVIEW` candidates for human selection.
- **Configuration (`config.yml` & `AppConfig`)**: Set `rules.sharpness_ratio: 0.20`, `rules.sharpness_window: 41`, `faces:` settings (`detector_score: 0.7`, `max_side: 3000`), and tolerated legacy v1 keys without error.
- **Version**: Bumped release candidate version to `2.0.0-rc1` (`2.0.0rc1` in `pyproject.toml`).
- **Python Requirement & Platform Notes (`pyproject.toml`, `README.md`)**: Updated `requires-python` to `>=3.11` and clarified exact CI matrix and synthetic smoke coverage across Linux, Windows, and macOS.
- **Author Metadata & Documentation Cleanup (`LICENSE`, `pyproject.toml`, `README.md`)**: Updated author/copyright metadata, removed the unused `docs/screenshots/export_structure.png` screenshot, and noted the self-assessed reject review across the three development shoots.

### Removed
- **Best-Frame Selection & Legacy Scoring Pipeline**: Removed `rank_burst_groups`, `is_best_frame`, `classification_score`, `confidence_score`, and active calls to legacy `blur`, `noise`, `exposure`, and `composition` scorers from the main pipeline.
- **YOLO & Ultralytics**: Removed `src/culler/ai/subject.py`, `subject_*` fields, `yolov8n.pt` download logic, and `ultralytics` from `requirements.txt` and `pyproject.toml`.
- **Research-Only Experiment Scripts**: Removed exploratory Stage 2/3 research scripts and their test suites from `v2-dev`.

### Known limitations
- **Blur rule calibration**: The `"soft everywhere"` blur threshold (`0.20`) was adjusted after inspecting Shoot C (`720` photos), so existing evaluation numbers on that shoot are not an independent lockbox check; a fresh held-back shoot test is pending.
- **Ranking scope**: Requires at least `8` `KEEP` picks (`16` recommended); cross-validation results varied across shoots (`0.58` to `0.70` AUC at `16` picks) and random-pick cross-validation may differ from sequential picks in real interactive review.
- **Network telemetry in MediaPipe**: After one-time model downloads into `models/`, image processing runs locally and gives identical outputs offline, but MediaPipe's native library still attempts Clearcut usage-logging connections to Google with no configuration flag to disable it; block network access at the OS level for strictly offline execution.
- **Platform support**: v2.0.0-rc1 has been tested only on macOS (Apple Silicon, Python 3.11); Windows and Linux are untested for this release.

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
