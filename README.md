# Local AI Culling

A local image-culling tool for photographers that separates clear technical defects (`REJECT`) from candidate frames (`REVIEW`), groups bursts, and serves a browser dashboard for review without modifying or copying your original photos.

## What it does
- Groups near-duplicate burst frames by capture time and perceptual similarity.
- Flags obvious technical defects (`REJECT`) using three conservative rules (blur across the whole frame, extreme exposure, and non-smiling closed eyes on a single face) while keeping everything else in `REVIEW`.
- Hardlinks results into `REVIEW/` and `REJECT/` folders (zero extra file copies) and opens a local review dashboard with optional ranking by your picks.

## What it does not do
- **No best-frame choice**: Automated burst ranking and `KEEP` selection were removed because technical scores did not reliably beat random choice inside a burst.
- **No taste verdict**: The engine never discards photos for composition, lighting style, or borderline sharpness.
- **Not a replacement for reviewing**: Every `REVIEW` frame (typically 95–100% of a shoot) still needs your eye; the tool only helps clear obvious rejects and surface frames similar to your picks.

---

## Results so far

| Shoot | Description | Photos | Keeps | Rejected | Keeps in REJECT | Ranking after 16 picks (`AUC`, top-30% keeper recall) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Shoot A** | Candid portraits | `237` | `42` | `4` (`1.7%`) | `0` | `AUC 0.70`, `58%` of remaining keepers in the top 30% |
| **Shoot B** | Group portraits | `108` | `38` | `4` (`3.7%`) | `0` | `AUC 0.58`, `35%` |
| **Shoot C** | Event photos with a few RAW files | `720` | `52` | `33` (`4.6%`) | `0` | `AUC 0.61`, `48%` |

- The blur rule was adjusted after looking at Shoot C, so the reject results above are not an independent test and a fresh-shoot check is still pending.
- The photographer reviewed every rejected photo on the three development shoots (41 photos) and would have discarded all of them; this was a self-assessment, not a blinded review.
- Ranking numbers come from cross-validation with picks chosen at random from the photographer's keeps, so real use (where the first picks are not random) may differ.
- Chance for "top 30%" is `30%`; `AUC 0.5` means no better than chance.

---

## Quick start

1. **Install dependencies** (Python 3.11 recommended):
   ```bash
   git clone https://github.com/codeby-arsb/local-ai-culling-v2
   cd local-ai-culling-v2
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e . --no-deps
   ```
   (`pip install -e . --no-deps` makes the `culler` package importable so `python -m culler.ranking` works.)
   On first run, two models download automatically into `models/` (`face_detection_yunet_2023mar.onnx` and `face_landmarker.task`).

2. **First run** (creates `output/` with hardlinks, metadata, and CSVs):
   ```bash
   python main.py -i path/to/photos -o output
   ```

3. **Open the dashboard**:
   ```bash
   python run_dashboard.py --output output --port 8000
   ```
   Then open `http://localhost:8000` (default `--port` is `8000`).

4. **Ranking CLI (optional)**:
   ```bash
   python -m culler.ranking --output output --picks picks.txt --out output/ranking.csv
   ```
   (`picks.txt` lists one picked filename per line.)

---

## How the three reject rules work

Configured in [`config.yml`](config.yml):

1. **"Soft everywhere" blur (`rules.sharpness_ratio: 0.20`, `rules.sharpness_window: 41`)**:
   Computes Laplacian variance on the central 50% crop (`crop_sharpness`) and the 90th percentile across an 8×8 tile grid (`tile_p90_sharpness`). Rejects (`Much softer than neighbouring shots`) only when **both** ratios against their 41-photo local capture-order medians fall below `0.20`. Deliberately conservative—typically rejects 0% to 5% of a shoot—so sharp off-center subjects with blurred backgrounds stay in `REVIEW`.
2. **Extreme exposure (`rules.brightness_min: 12`, `rules.brightness_max: 245`)**:
   Rejects frames whose mean preview brightness falls below `12` (`Nearly black frame`) or above `245` (`Nearly white frame`).
3. **Single-face non-smiling closed eyes (`faces.detector_score: 0.7`, `faces.max_side: 3000`, `expression.closed_mean_threshold: 0.6`, `expression.closed_min_threshold: 0.5`)**:
   Runs YuNet face detection and upscaled MediaPipe FaceLandmarker blendshapes. Rejects (`Eyes closed`) only when `face_count == 1`, `mean(blink_left, blink_right) >= 0.6`, `min(blink_left, blink_right) >= 0.5`, and `smile_mean < 0.4`. Multi-face photos (`face_count >= 2`) are never auto-rejected for blinking.

---

## Rank by your picks (experimental)

Optional and **off by default**; photos load in their default order. Once you save at least **8 `KEEP` decisions** in the dashboard (16 recommended for steadier weights), clicking **Rank by my picks (experimental)** calls `POST /api/rank` to fit a lightweight L2 logistic regression on 7 facial/expression summary features (`culler.ranking.personalize`) and reorders only the undecided `REVIEW` photos. `REJECT` and already-decided photos keep their places, and **Back to capture order** restores the initial order.

---

## Privacy and network

- **One-time model download**: `models/face_detection_yunet_2023mar.onnx` and `models/face_landmarker.task` are downloaded once into `models/`. After those files exist locally, the pipeline runs and produces identical classification and feature results with network access blocked.
- **MediaPipe logging attempts**: The MediaPipe library attempts to contact a Google logging service (Clearcut). We saw connection attempts fail when network access was blocked (`Failed to send to clearcut: INTERNAL: ...`), and saw about `4.9` KB out and `5.5` KB in during a 4-minute run with network allowed; we did not inspect what is sent, and there is no setting or environment variable to disable it.
- **Strictly offline use**: To prevent any outbound traffic, block network access at the OS level—for example on macOS with `sandbox-exec`:
  ```bash
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python main.py -i path/to/your/photos -o output
  ```
  On other platforms (or system-wide on macOS), block outbound network access for Python with an OS or local firewall.

---

## Platform support

Python 3.11 or newer is required. Full manual testing was done only on **macOS with Apple Silicon**. GitHub Actions CI runs dependency installation, `ruff` linting, and the `35` unit tests on **Linux, Windows, and macOS with Python 3.11**, and also on **Linux with Python 3.12**, plus an experimental pipeline smoke run on the same three systems with Python 3.11. The automated smoke test uses synthetic images without faces, so face detection, the eyes-closed rule, and the ranking features are tested on Windows and Linux only through unit tests with mocked detectors. Windows and Linux are checked only by automated tests so far; reports are welcome.

---

## Limitations

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) for current design boundaries, dataset scaling notes, and validation scope.

---

## Licence and third-party notices

This project is released under the MIT Licence ([LICENSE](LICENSE)). Runtime dependency and pretrained model licences are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src/ scripts/ tests/
```

---

## Contributing

If the tool misses an obvious defect or rejects a frame you wanted to keep, please open an issue with:
- Shoot size, keep count, reject count, and how many keeps landed in `REJECT`.
- Which rule fired (`Much softer than neighbouring shots`, `Eyes closed`, brightness, or missed blink) alongside an anonymised example row (`classification.csv` metrics such as `crop_sharpness`, `tile_p90_sharpness`, `face_count`, `blink_left`, `blink_right`, `smile_mean`) rather than client photographs or personal paths.
