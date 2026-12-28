# Known Limitations - Version 2.0.0-rc1

This document lists the current known limitations, intentionally postponed features, and technical constraints. Sections 1 to 6 describe the pipeline as a whole; section 7 covers the v2 reject rules and ranking.

## 1. Supported Image Formats
- **Read:** `.jpg`, `.jpeg`, `.png`, and RAW files (`.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`) through rawpy/LibRaw.
- **RAW previews:** RAW files are analysed through the camera's embedded JPEG preview. Face detection uses that preview at its native size; sharpness and brightness use a copy reduced to fit 1920x1080. RAW files without a usable embedded preview are decoded at half size, which is slow.
- **Not supported:** `.heic` and video files are skipped.

## 2. Dataset Size, Speed, and Disk Use
- **Speed:** Photos are analysed in up to 4 worker processes (`--workers` to change). On a 10-core Apple Silicon Mac three shoots of 24–33-megapixel JPEGs averaged about 0.16 s per photo (1,065 photos in 168 s, against 359 s before parallel analysis), so a 5,000-photo shoot takes roughly 13 minutes. Smaller computers will be slower.
- **Burst grouping:** Each photo is compared only with the first frame of the current burst, so memory use grows linearly with shoot size.
- **Preview cache:** Previews are stored in `<output>/.internal/previews/` and reused on later runs of the same files. The 500 MB cache limit only removes previews from earlier runs; previews of the current run are always kept because the dashboard needs them (RAW photos have no other browser-viewable image). A large shoot can therefore use more than 500 MB here.

## 3. Hardware Requirements
- Everything runs on the CPU. There is no GPU or Neural Engine acceleration yet.
- Fully tested only on macOS with Apple Silicon and Python 3.11.

## 4. Workflow Constraints
- **Output:** The engine creates hardlinks in `REVIEW/` and `REJECT/` (and keeps an empty `KEEP/` for your own selections). Hardlinks require the input and output folders to be on the same volume, and they are not supported on exFAT or FAT32 drives (common on external SSDs and memory cards). In those cases the two folders stay empty and a warning explains why; `final_export.csv` and the dashboard still work, and the dashboard shows the originals from where they are. It does not edit Lightroom catalogs (`.lrcat`).
- **Home page:** One shoot is open at a time, also with several browser tabs, and one analysis runs at a time. Photos can't be dropped onto the page, because browsers don't tell a page where a folder is. Analysing a folder again after adding or removing photos starts that shoot's picks over.
- **Cull by moment:** New, and not yet timed against any other way of culling. Number keys reach the first nine frames; click the rest. Moments follow burst grouping, so a burst split by the grouping appears as two moments. Shoots analysed before capture times were saved are shown in filename order.
- **Good and not good:** The good ones are simply the best third of each shoot. There is no fixed bar, so a very strong shoot has good photos below the line and a weak one has poor photos above it. On seven shoots they held about half of the photos the photographer had kept, and at least one photo from 7 in 10 of the moments kept. In an earlier test, correcting every such mark took more work than marking the keepers from scratch, so treat the split as a starting point: fix what stands out, then ask for the best few.
- **Top photos (Pick for me in the code and changelog):** About one in three picks matched what the photographer kept on earlier tests (six shoots, 20 picks each), so expect to swap many. It needs a taste library with at least 20 keeps and works best with the optional aesthetic model on both this shoot and earlier ones; without them it falls back to the aesthetic score or to variety alone. Earlier shoots in the library only gain photo descriptions when they are analysed or opened again with the aesthetic model installed.
- **Suggest my set:** Finds about 4 in 10 of the moments a photographer kept something from, so expect to swap photos. It does not check that everyone in the shoot is included. Look-alikes are found with the optional aesthetic model; without it they are matched by overall colour and layout, which is cruder. It does not learn from your swaps yet, and suggesting again starts the set over.
- **Star ratings:** Checked with ExifTool, not yet in Lightroom or Capture One themselves. Stars go into JPEG copies and into `.xmp` files next to ARW, CR2, CR3, NEF, RAF, RW2 and ORF files. DNG and PNG keepers can be copied but not rated, because Adobe apps read a DNG's rating from inside the file. Apps that already imported a photo may need to be told to reread its metadata.
- **Duplicate filenames:** Photos are identified by filename. When two photos in different subfolders share a name (for example two cameras both writing `DSC00001.JPG`), the later one in sorted path order is shown and exported as `<subfolder>__<name>`. Keep lists used by the evaluation scripts must use that name for those photos.
- **RAW+JPEG pairs:** A RAW file and its JPEG twin (`IMG_1.CR2` and `IMG_1.JPG`) are treated as two separate photos.

## 5. Detection Boundaries
- **Burst grouping:** Frames are grouped when they are within 10 seconds of the burst's first frame and have similar perceptual hashes. Fast-moving subjects can split one burst into several groups; the thresholds are hard-coded.
- **Two-camera shoots:** The blur rule compares each photo with its neighbours in capture order, regardless of which camera took them. Camera clocks that are out of sync, or cameras with very different sharpness, make that comparison less reliable.

## 6. Intentionally Postponed Features
- Lightroom Classic catalog integration.
- Custom threshold tuning in the dashboard.
- Video file culling.

## 7. v2.0 Engine Limitations & Design Boundaries
- **Deliberately Conservative "Soft Everywhere" Blur Rule (`crop_sharpness` & `tile_p90_sharpness`)**: A photo is rejected for blur only when *both* its central 50% crop ratio and its 8x8 tile 90th-percentile ratio fall below `rules.sharpness_ratio` (default `0.20`) relative to their 41-photo local capture-order medians. This design is deliberately conservative to protect sharp off-center subjects in event and group photography, and typically rejects 0 to 5 percent of a shoot. Extremely blurred shots near other blurred shots in long continuous sequences will remain in `REVIEW` if the local median itself is low.
- **Single-Face Blink Reject Rule**: Closed-eyes rejection intentionally applies only when `face_count == 1`, `mean(blink_left, blink_right) >= 0.6`, `min(blink_left, blink_right) >= 0.5`, and `smile_mean < 0.4`. Group photos with 2 or more detected faces are never auto-rejected for blinking so candid multi-person moments are preserved.
- **Validation Evidence Scope**: The v2 thresholds (`rules.sharpness_ratio = 0.20`, `rules.sharpness_window = 41`, `faces.detector_score = 0.7`) were developed and evaluated across three real portrait and event shoots (1,065 total photos, 132 photographer keeps). Performance on other genres (wildlife, sports, astrophotography) has not been formally benchmarked yet.
- **Best-Frame Selection Removed**: Automated burst ranking and `KEEP` selection were removed in v2 because evaluation against real photographer selections showed technical burst-ranking heuristics performed no better than random chance. Bursts remain grouped for human selection in the dashboard.
- **Aesthetic score (`culler.ai.aesthetic`, Optional)**: Rates general looks, not your taste, from the centre square of a small copy, so it ignores the edges of wide photos and cannot choose between near-identical frames (right 59% of the time, chance 50%). On six shoots it raised average ranking AUC by 0.02 to 0.04, mostly because of one stage event; three shoots lost 0.01 at 16 picks. Needs PyTorch and, in practice, a GPU.
- **Second look (`culler.ai.emotion`, Optional)**: Runs only on Macs with Apple silicon, about 1.3 s per look on an M5 with two looks per photo, and needs 5.6 GB of disk. It gives an emotion score and seven checklist marks. How much each mark counts was learned from one photographer's seven shoots: nearly all the weight is on the worst-looking face and the sharpness of the main face, while pose, light and "something happening" added nothing. The model hardly notices a tilted horizon. On four newer shoots the emotion score alone barely helped (47 keeps in 101 picks against 46). It only counts when picking from a whole shoot. Shoots looked at before the checklist was added use the emotion score alone until `python -m culler.ai.emotion --output <shoot>` is run.
- **Photos set aside as blurry**: On the same four shoots 6 of 101 keeps were set aside this way, all with a visible face. On two older shoots only 5 of 53 such photos were keeps, so the rule was left as it is; look through the not good ones.
- **Taste library (`culler.taste`, Experimental)**: Learns only from seven face numbers per photo plus the optional aesthetic score, so it barely sees composition, moment or light. The figures below are without the aesthetic score; with it, earlier shoots alone average AUC 0.60 / 41% and the stage event 0.58. Tested on six shoots, earlier shoots alone ranked a new shoot a little below 8 picks on average (AUC 0.56 vs 0.58; 37% vs 39% of keeps in the top 30%) and worse than chance on a stage event (AUC 0.40), where keeps had more "closed eyes" (people reading or looking down) than in other shoots. It does not know shoot types. Combining earlier shoots with 8+ picks was worse, so they are only used until a shoot has 8 picks. Photos are matched to a keeps folder by name without extension, so renamed exports and duplicate names from different folders (`<subfolder>__<name>`) do not match. The library is per computer and per user account; there is no sync or export yet.
- **Personalized Ranking (`culler.ranking`, Experimental)**: Without a taste library, requires at least 8 picks (16 recommended) and only reorders existing `REVIEW` candidates without rejecting photos. Across test shoots, performance varied from roughly half of remaining keeps landing in the top 30% (vs 30% chance) down to no clear gain over a simple sharpness baseline on smaller shoots.

## 8. Privacy and network
- **One-time model downloads**: Both face models (`models/face_detection_yunet_2023mar.onnx` and `models/face_landmarker.task`) download once into `models/` if absent. After they are downloaded, all analysis runs locally and produces identical results with network access blocked.
- **MediaPipe logging attempts**: The MediaPipe library attempts to contact a Google logging service (Clearcut). We saw connection attempts fail when network access was blocked (`Failed to send to clearcut: INTERNAL: ...`) and observed about `4.9` KB out and `5.5` KB in during a 4-minute run with network allowed; we did not inspect what is sent, and there is no configuration option or environment variable to disable it.
- **Strictly offline operation**: Block outbound network access at the OS level—for example on macOS via:
  ```bash
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python main.py -i path/to/your/photos -o output
  ```
  or use a local OS firewall rule to deny network access for Python.
