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
- **Central Subject Assumption (`crop_sharpness`)**: Relative sharpness comparison uses the central 50% crop of the preview. Off-center subjects placed near the extreme edges of a frame (with blurred central backgrounds) may be misread by the centre-crop blur check.
- **Single-Face Blink Reject Rule**: Closed-eyes rejection intentionally applies only when `face_count == 1`, `mean(blink_left, blink_right) >= 0.6`, `min(blink_left, blink_right) >= 0.5`, and `smile_mean < 0.4`. Group photos with 2 or more detected faces are never auto-rejected for blinking so candid multi-person moments are preserved.
- **Validation Evidence Scope**: The v2 thresholds (`rules.sharpness_ratio = 0.30`, `rules.sharpness_window = 41`, `faces.detector_score = 0.7`) were validated on two real portrait/event shoots (345 total photos, 80 photographer keeps). Performance on other genres (wildlife, sports, astrophotography) has not been formally benchmarked yet.
- **Best-Frame Selection Removed**: Automated burst ranking and `KEEP` selection were removed in v2 because evaluation against real photographer selections showed technical burst-ranking heuristics performed no better than random chance. Bursts remain grouped for human selection in the dashboard.
- **Personalized Ranking (`culler.ranking`, Experimental)**: Requires at least 8 picks (16 recommended) and only reorders existing candidates without rejecting photos. Across two test shoots, about half of remaining keeps reached the top 30% on the 42-keep shoot after 8–16 picks (vs 30% chance), while the 38-keep shoot showed no clear gain over a simple sharpness baseline.
