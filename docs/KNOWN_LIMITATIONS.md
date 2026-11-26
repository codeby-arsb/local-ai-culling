# Known Limitations - Version 1.0

This document outlines the current known limitations, intentionally postponed features, and technical constraints of Version 1.0. This serves as a reference for users and a roadmap for future v1.x and v2.0 enhancements.

## 1. Supported Image Formats
- **Currently Supported:** .jpg, .jpeg, .png, and standard .CR2/.NEF raw formats.
- **Limitation:** Advanced modern RAW formats (like .CR3, .ARW compressed, or .HEIC) may lack full support or metadata extraction depending on the underlying OS libraries and rawpy version capabilities.
- **Future Roadmap:** Expansion to native .HEIC and expanded RAW support in v1.1.

## 2. Dataset Size & Memory Usage
- **Recommended Size:** Best performance is achieved with sets of 500 to 2,000 images per run. 
- **Limitation:** Because the pipeline performs duplicate detection globally across the entire dataset (via perceptual hashing), memory usage grows non-linearly. Datasets exceeding 5,000 images may experience significant memory pressure and slower duplicate processing.
- **Future Roadmap:** Implementing batched or chunked perceptual hash comparisons for infinite-scale datasets (v1.x).

## 3. Hardware Requirements
- **Current State:** Platform-neutral processing with native Apple Silicon (arm64 / ARM NEON / MPS) and Windows/Linux (x86_64 / CUDA) compatibility.
- **Performance:** On Apple Silicon M-series processors, the full AI quality pipeline processes images at ~60–85ms per image. On older dual-core processors, processing times may average ~300ms–800ms.
- **Future Roadmap:** Formal batch-level GPU/MPS acceleration profiles for multi-image concurrency (v2.0).

## 4. Workflow Constraints
- **Session Persistence:** Currently, closing the dashboard and terminating the local server clears the immediate UI state. Although metadata and CSVs are permanently saved on disk, the UI does not dynamically "reload" a past state if the backend is reset.
- **Destructive Culling:** The engine outputs hardlinks to KEEP/REVIEW/REJECT folders. It does not natively edit Lightroom catalogs (.lrcat) or generate XMP sidecar rating files.

## 5. AI Detection Boundaries
- **Horizon Tilt (Experimental):** The composition module currently performs an experimental horizon-tilt check using line detection. When no horizon is found, it defaults to a neutral score (1.0). This score is experimental and does not affect the KEEP/REVIEW/REJECT classification decision matrix.
- **Duplicate Detection (Burst):** High-speed sports photography or heavy continuous shooting where subjects move significantly between frames might falsely split a single burst into multiple unique groups. The temporal threshold is currently hard-coded.
- **Editability Engine:** Only evaluates luminance clipping (blown highlights / crushed shadows). It does not yet evaluate extreme white balance shifts or color channel clipping.

## 6. Intentionally Postponed Features
- Lightroom Classic Plugin integration.
- Custom threshold tuning UI sliders.
- Video file culling.

## 7. v2.0 Engine Limitations & Design Boundaries
- **Deliberately Conservative "Soft Everywhere" Blur Rule (`crop_sharpness` & `tile_p90_sharpness`)**: A photo is rejected for blur only when *both* its central 50% crop ratio and its 8x8 tile 90th-percentile ratio fall below `rules.sharpness_ratio` (default `0.20`) relative to their 41-photo local capture-order medians. This design is deliberately conservative to protect sharp off-center subjects in event and group photography, and typically rejects 0 to 5 percent of a shoot. Extremely blurred shots near other blurred shots in long continuous sequences will remain in `REVIEW` if the local median itself is low.
- **Single-Face Blink Reject Rule**: Closed-eyes rejection intentionally applies only when `face_count == 1`, `mean(blink_left, blink_right) >= 0.6`, `min(blink_left, blink_right) >= 0.5`, and `smile_mean < 0.4`. Group photos with 2 or more detected faces are never auto-rejected for blinking so candid multi-person moments are preserved.
- **Validation Evidence Scope**: The v2 thresholds (`rules.sharpness_ratio = 0.20`, `rules.sharpness_window = 41`, `faces.detector_score = 0.7`) were developed and evaluated across three real portrait and event shoots (1,065 total photos, 132 photographer keeps). Performance on other genres (wildlife, sports, astrophotography) has not been formally benchmarked yet.
- **Best-Frame Selection Removed**: Automated burst ranking and `KEEP` selection were removed in v2 because evaluation against real photographer selections showed technical burst-ranking heuristics performed no better than random chance. Bursts remain grouped for human selection in the dashboard.
- **Personalized Ranking (`culler.ranking`, Experimental)**: Requires at least 8 picks (16 recommended) and only reorders existing `REVIEW` candidates without rejecting photos. Across test shoots, performance varied from roughly half of remaining keeps landing in the top 30% (vs 30% chance) down to no clear gain over a simple sharpness baseline on smaller shoots.

## 8. Privacy and network
- **One-time model downloads**: Both face models (`models/face_detection_yunet_2023mar.onnx` and `models/face_landmarker.task`) download automatically on first run if absent. Once present in `models/`, all image processing runs locally and produces identical results with network access blocked.
- **MediaPipe Clearcut telemetry**: MediaPipe's native C++ library embeds an analytics client (Clearcut) that may periodically attempt to upload usage statistics; MediaPipe's Task API provides no configuration option or environment variable to disable it. Inspection of the binary's protobuf definitions shows session, platform, latency, and invocation-count fields, though we did not inspect packet contents beyond our runtime observation.
- **Observed runtime network activity**: Sampling a 720-photo run every 5 seconds with `lsof -nP -i` across the PID tree observed no open remote hosts or ports (short-lived sockets completing between 5-second polls are missed by `lsof`), whereas macOS `nettop` recorded `4,862` bytes out and `5,520` bytes in on the pipeline worker process (`nettop` does not expose remote hosts or payloads). Running a 400-photo subset for over 2 minutes with network blocked yielded identical classifications and emitted `Failed to send to clearcut: INTERNAL: ...` errors.
- **Strictly offline operation**: Block outbound network access at the OS layer—for example on macOS via:
  ```bash
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python main.py -i path/to/your/photos -o output
  ```
  or by using a local firewall rule to deny network access for the Python interpreter.
