# Local AI Culling

[![CI](https://github.com/codeby-arsb/local-ai-culling/actions/workflows/ci.yml/badge.svg)](https://github.com/codeby-arsb/local-ai-culling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A photo-culling assistant for photographers that runs entirely on your own computer. Point it at a shoot folder and it groups bursts, pulls out the frames with clear technical defects (missed focus everywhere, black or white frames, closed eyes), and opens a local dashboard where you go through the rest. Your photos are never uploaded or modified.

![Dashboard in browser mode](docs/screenshots/browser_mode.jpg)

## Why this exists

After a shoot you come home with anywhere from 500 to 6,000 photos, and most of the evening goes into flicking through near-identical frames to find the ones worth editing. Cloud culling services can speed that up, but they need you to upload your clients' photos to someone else's servers.

This project started as an attempt to do that work locally. It is built and tested on real shoots (portraits, group photos, events), and every claim below about how well it works comes from comparing its output with the photos the photographer actually kept.

## What it does today

- **Separates clear defects from everything else.** Each photo ends up in `REVIEW` (you decide) or `REJECT` (a clear technical problem, with a plain-language reason). The rules are deliberately cautious and usually reject 0–7% of a shoot. On the three shoots used to build the rules, none of the photographer's keeps were rejected; on a separate test shoot, 8 of 88 rejects were keeps (see [Results so far](#results-so-far)).
- **Explains every reject.** You see `Much softer than neighbouring shots`, `Nearly black frame`, `Nearly white frame`, or `Eyes closed`, never just a score.
- **Groups bursts.** Frames taken within a few seconds that look alike are grouped, so you can step through a burst and pick one.
- **Lets you cull one moment at a time (new).** See a whole burst at once with faces lined up, press the number of the frame you want, and move on. See [Cull by moment](#cull-by-moment).
- **Reads faces and expressions.** OpenCV's YuNet detector finds faces, and MediaPipe's face landmarker measures blinks, smiles and gaze. A laughing face with squinted eyes is not treated as a blink, and group photos are never rejected for one person blinking.
- **Gives you a local review dashboard.** It has a grid view, a single-photo inspector with face and eye overlays, keyboard shortcuts for fast decisions, and an experimental "Rank by my picks" button that reorders the remaining photos to look more like the ones you kept.
- **Leaves your originals alone.** The `REVIEW/` and `REJECT/` folders are filled with hardlinks, which point at the same files without using extra disk space.
- **Supports JPEG, PNG and RAW.** RAW files (`.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`) are read through their embedded camera preview, so analysis stays fast.

## What it does not do (yet)

- **It does not choose your keepers.** Earlier versions tried to pick the best frame in each burst automatically. On real shoots that did no better than picking at random, so it was removed. Every `REVIEW` photo still needs your eye.
- **It does not judge taste.** Composition, light, mood and borderline sharpness are your call; the engine never rejects for them.
- **It is not an installed app yet.** You start it with one command in a terminal; everything after that happens in your browser.

## Cull by moment

Open a shoot from the [home page](#quick-start) and press **Start culling**. Each screen is one moment: all frames of a burst side by side, with a close-up of every face underneath. You press the number of the frame you want and the others are set aside.

| Key | Action |
| :---: | :--- |
| `1`–`9` | Keep that frame, set the others aside, go on |
| `X` / `A` | Keep none / keep all |
| `Shift`+`1`–`9`, then `Enter` | Keep several |
| `Z` | Zoom every frame to the same spot; the mouse moves them together |
| `U` | Undo |
| `←` `→` | Look around without deciding |
| `F` | Finish |

When you finish, you can copy your keepers (or only [your set](#suggest-my-set)) to a folder or pass them on as star ratings (XMP). RAW files get a small `.xmp` file next to them. An `.xmp` file from another app is never overwritten, and original photos are never changed.

### Pick for me

Don't want to cull at all? On the culling page's start screen, say how many photos you need and press **Pick for me**. It picks a varied set from the whole shoot (rejects left out), and you go through only the picks, each next to its look-alikes, swapping any you don't like.

While checking, press `M` (**More like this**) to see the most similar photos from the whole shoot and add any of them with a click. The start screen also sums up the shoot: how many photos show one person, a few people or a group, and which photos were set aside and why.

**Teach it your taste.** Already culled a shoot in another app? On the same screen, choose a folder with copies of the photos you kept. The tool first tells you how many of its own picks you had kept, then learns from the whole shoot for the next ones. Replayed on seven shoots with 20 picks each, learning from full folders of keeps matched 51 of 140 picks, against 35 with nothing learned. Learning only from swapped picks stayed between 35 and 40, so your swaps are remembered too, but whole shoots are what help.

It learns from the photos you kept on earlier shoots: the face numbers, and what the photos show (from the optional aesthetic model). Tested on six shoots, each picked using only the other five, 42 of its 120 picks (20 per shoot) were photos the photographer had kept; random varied picks got 23, and the face numbers alone 32. So it gets about one in three right today: a first draft to correct, not a finished selection.

### Suggest my set

On a good shoot you may like far more photos than you would ever use. On the finish screen, say about how many you need and the tool suggests that many from the photos you kept. It takes one photo per burst before any second one and avoids photos that look alike. You then go through groups of look-alikes with the suggestion marked: `Enter` accepts it, a number key uses another photo instead. Photos you don't use stay in your keepers.

It is a starting point, not a verdict. On six shoots (3,875 photos), when it picked as many photos as the photographer had kept, it covered 194 of the 519 moments they kept something from. Taking the best-scored photos covered 154. Almost all of the gain comes from the one-per-burst rule.

### Why culling shows no AI suggestions

We checked whether the analysis could point at the right frame within a burst. In 258 bursts where the photographer kept exactly one frame, the frame with the more open eyes was the keeper 51% of the time against its neighbours, the sharper face 50%, and the bigger smile 59%. Chance is 50%. A hint that wrong would slow you down, so the page just makes the frames easy to compare.

**Is it faster?** We don't know yet. On six shoots it turns 3,875 photos into 2,578 moments, but nobody has timed it against their usual way. The start page has a "Compare with your usual way" option that measures this, and results are welcome as an issue.

## A tour of the dashboard

The screenshots below come from a real 108-photo group-portrait shoot, shown with the subjects' permission.

**Inspector with face and eye overlays.** Open any photo to see the detected face, eye state and expression.

![Inspector mode with face overlay](docs/screenshots/inspector_mode.jpg)

**Every reject comes with a reason.** Here both eyes are closed and the subject isn't smiling, so the photo goes to `REJECT` with the reason shown next to it.

![A rejected photo with the reason "Eyes closed"](docs/screenshots/reject_eyes_closed.jpg)

**All rejects at a glance.** Filter to `REJECT` and check them in seconds before deleting anything. This shoot had 4.

![The REJECT filter showing four eyes-closed photos](docs/screenshots/reject_filter.jpg)

**Rank by my picks (experimental).** After you mark at least 8 keepers, the remaining photos can be reordered to put the ones most like your picks first. The banner tells you what it has learned so far.

![Photos reordered by similarity to the photographer's picks](docs/screenshots/rank_by_picks.jpg)

## How it works

```mermaid
graph TD
    A[Read photos and EXIF] --> B[Make previews<br/>JPEG resize or RAW embedded preview]
    B --> C[Sharpness and brightness]
    B --> D[Faces: YuNet + MediaPipe blinks and smiles]
    C --> E[Group bursts]
    D --> E
    E --> F[Safe reject rules]
    F --> G[REVIEW / REJECT hardlinks + CSV + metadata]
    G --> H[Local dashboard at localhost:8000]
```

Your photos are only read; copies and star ratings are made only when you ask for them. Previews and analysis results go into the output folder you choose.

### The three reject rules

All thresholds live in [`config.yml`](config.yml).

1. **Soft everywhere** (`Much softer than neighbouring shots`). Sharpness is measured on the central half of the frame and on the sharpest parts of an 8×8 grid. Each is compared with the 41 photos taken around it. A photo is rejected only when *both* are below 20% of their neighbours, so a sharp subject against a blurred background stays in `REVIEW`.
2. **Extreme exposure** (`Nearly black frame` / `Nearly white frame`). The average brightness is below 12 or above 245 on a 0–255 scale.
3. **Closed eyes on a single face** (`Eyes closed`). There is exactly one face, both eyes are closed (blink scores averaging at least 0.6, neither below 0.5), and the person isn't smiling. Photos with two or more faces are never rejected for blinking.

## Results so far

| Shoot | Type | Photos | Keeps | Rejected | Keeps wrongly rejected | Ranking after 16 picks (AUC, keeps in top 30%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| A | Candid portraits | 237 | 42 | 4 (1.7%) | 0 | AUC 0.70, 58% |
| B | Group portraits | 108 | 38 | 4 (3.7%) | 0 | AUC 0.58, 35% |
| C | Event, a few RAW files | 720 | 52 | 33 (4.6%) | 0 | AUC 0.61, 48% |
| D (held-out test) | Travel, two cameras | 1,307 | 268 | 88 (6.7%) | 8 | AUC 0.55, 35% |

How to read this:

- **AUC.** AUC 0.5 is a coin flip and 1.0 is perfect.
- **Keeps in top 30%.** Chance is 30%.
- **The blur rule was tuned on shoots A–C.** It was adjusted after looking at shoot C, so those reject numbers are not an independent test.
- **Shoot D is the honest test.** It was kept aside and only run once the rules were frozen. There, 8 of the 88 rejected photos were ones the photographer kept, and ranking by picks was barely better than chance. Improving both is the current work.
- **Rejects on A–C were checked by hand, by the photographer.** They reviewed all 41 rejected photos and would have discarded every one. That was a self-assessment, not a blinded review.
- **The ranking test used random picks.** The picks were drawn at random from the photographer's keeps, and real use may differ.

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/codeby-arsb/local-ai-culling.git
cd local-ai-culling
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Start it:

```bash
python run_dashboard.py
```

The home page opens in your browser. Choose the folder with your photos, wait for the analysis, then say how many photos you need. Each shoot gets its own folder in `Pictures/Local AI Culling` (change it with `shoots.folder` in `config.yml`), and the home page lists the shoots you can go back to. The photos you copy at the end are in that shoot's `FINAL/` folder, ready to import into Lightroom or another app.

The first run downloads two small face models into `models/`. After that, everything runs offline. Photos are analysed on several CPU cores at once.

You can also do both steps from the command line, with an output folder of your choice (`--workers 1` uses one CPU core):

```bash
python main.py -i path/to/your/shoot -o output --open
python run_dashboard.py --output output --port 8000
```

### Grid view keys

The older grid view is at `http://localhost:8000/grid`.

| Key | Action |
| :---: | :--- |
| `A` | Agree with the suggestion |
| `K` | Mark as keep |
| `V` | Move to review |
| `R` | Mark as reject |
| `S` | Skip |
| `Z` | Zoom |
| `←` `→` | Previous / next photo without saving |

### What you get

```text
output/
├── REVIEW/              hardlinks to photos for you to go through
├── REJECT/              hardlinks to photos with a clear defect
├── KEEP/                your keepers, when you use "Copy keepers to a folder"
├── FINAL/               only your set, when you copy that
├── final_export.csv     one row per photo: decision, reason, burst, face info
├── session.json
└── .internal/           previews and per-photo metadata used by the dashboard
```

Hardlinks need the output folder on the same drive as the photos, and they don't work on exFAT-formatted drives, which many external SSDs use. In those cases `REVIEW/` and `REJECT/` stay empty, but `final_export.csv` and the dashboard work as usual. See [Known limitations](docs/KNOWN_LIMITATIONS.md).

### Rank by your picks from the command line

```bash
python -m culler.ranking --output output --picks picks.txt --out output/ranking.csv
```

`picks.txt` lists one filename per line. You need at least 8 picks (16 is better). Ranking only reorders photos; it never rejects anything.

### Optional: the aesthetic score

A free model (LAION's aesthetic predictor on OpenAI's CLIP) can rate how good each photo looks in general. "Rank by my picks" then uses that next to the face numbers. It never rejects anything, and it runs on your computer.

```bash
pip install -r requirements-aesthetic.txt
```

That's all: with a GPU (Apple Silicon or NVIDIA) it switches on by itself. The packages take about 1 GB. The first run downloads the model (1.7 GB) and keeps 0.6 GB of it. On an M-series Mac it takes about 0.03 seconds per photo. To add it to a shoot you analysed earlier:

```bash
python -m culler.ai.aesthetic --output output
```

Set `aesthetic: enabled: false` in `config.yml` to switch it off, or `true` to run it without a GPU (slow).

### Your taste library

Every KEEP or REJECT you press in the dashboard is also saved to one local file, `~/.local-ai-culling/taste.db`, so "Rank by my picks" can learn from your earlier shoots, not just the one in front of you. Once it holds at least 20 of your keeps, the button works before you've picked anything in a new shoot.

You can fill it from shoots you've already culled elsewhere: analyse the shoot, then point it at the folder of photos you kept (matched by name, so JPEG exports of RAW keeps work):

```bash
python main.py -i path/to/old_shoot -o old_shoot_output
python -m culler.taste import --output old_shoot_output --keeps path/to/old_shoot_keeps
python -m culler.taste list                 # what it has learned from
python -m culler.taste forget "old_shoot"   # remove a shoot again
```

A shoot counts in full (every photo you didn't keep as "not kept") once it was imported this way or you've decided every photo in the dashboard. Until then only your explicit KEEP and REJECT presses count.

## Where this is heading

The long-term goal is a culling assistant that learns your own taste. The workflow would be:

1. **Drop a folder** onto a small desktop app.
2. **The model sorts every photo** into likely keeps, likely rejects, and ones it isn't sure about.
3. **You flip anything it got wrong.**
4. **It learns from every correction, across all your shoots,** so over time you spend less time double-checking it.

Step 4 has started: the [taste library](#your-taste-library) remembers your decisions across shoots. Where things stand, tested on six of the photographer's shoots (each one ranked using the other five). Each cell is rank quality (AUC, 0.5 = chance) and the share of keeps in the top 30% (chance 30%):

| | Face numbers only | With the [aesthetic score](#optional-the-aesthetic-score) |
| :--- | :---: | :---: |
| No picks, earlier shoots only | 0.56 / 37% | 0.60 / 41% |
| 8 picks in this shoot | 0.58 / 39% | 0.61 / 42% |
| 16 picks in this shoot | 0.60 / 42% | 0.63 / 46% |
| Earlier shoots + 8 or 16 picks | 0.54–0.55 / 34–37% | 0.58–0.59 / 40–41% |

- **The aesthetic score helps some shoots a lot and others not at all.** Most of the gain comes from one stage event (16 picks: 0.59 → 0.76). Two other shoots gained a little and three lost 0.01. Leaving the stage event out, the averages barely move.
- **Earlier shoots give a head start, not a replacement.** With no picks they come close to what 8 picks do, so ranking is available as soon as a shoot opens.
- **A different kind of shoot can fool them.** On the stage event (Genesis) the face numbers alone ranked *worse* than chance (AUC 0.40; 0.58 with the aesthetic score). In the other shoots the keeps had fewer closed eyes; there, the keeps were people reading or looking down at the stage, which the face model scores as blinks. Taste depends on the kind of shoot, and the library doesn't know shoot types yet.
- **They don't add to picks yet.** Mixing earlier shoots into 8+ picks was worse on average, so from 8 picks on, ranking uses the current shoot's picks only.
- **All of this is still weak.** The ranking sees seven face numbers (smile, blinks, gaze and so on) and at most one number for overall looks, which says little about the moment.
- **Picking between near-identical frames is the hard part.** Image-understanding models (CLIP, DINOv2, run locally) helped on an event shoot. On a portrait shoot they didn't, because most decisions there were between near-identical frames.

Choosing between those twins is the current research focus. Later, an opt-in "show me every photo of this person" view is planned, also fully local.

See [ROADMAP.md](docs/ROADMAP.md) for the full list.

## Privacy and network

- **The taste library stays on your computer.** `~/.local-ai-culling/taste.db` holds photo filenames, the shoot's folder name, seven face numbers per photo (smile, blink and so on), the optional aesthetic score and your decisions. It holds no photos, previews or file paths. Set `taste: enabled: false` in `config.yml` to stop recording, or delete the file to start over.

- **Two downloads, once.** The only downloads are the two face models (`face_detection_yunet_2023mar.onnx` and `face_landmarker.task`) on first run, plus the aesthetic model from Hugging Face and GitHub if you install that option. After that, analysis gives identical results with the network switched off.
- **MediaPipe tries to send logs to Google.** The MediaPipe library tries to reach a Google logging service (Clearcut) on its own. With the network blocked those attempts fail harmlessly. With it allowed, we measured about 4.9 KB sent and 5.5 KB received in a 4-minute run. We have not inspected what is sent, and MediaPipe has no setting to turn it off.
- **Blocking it completely.** To be certain nothing leaves your machine, block network access for the run. On macOS:

  ```bash
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python main.py -i path/to/your/shoot -o output
  ```

  On Windows or Linux, use a firewall rule for Python.
- **The dashboard stays on your computer.** It listens only on `127.0.0.1` and loads nothing from the internet.

## Platform support

- **macOS on Apple Silicon** is the only platform tested by hand.
- **Linux and Windows** are checked by GitHub Actions on every update, and macOS on request: installation, linting and the unit tests with Python 3.11 (and Python 3.12 on Linux), plus a pipeline smoke run on synthetic images.
- **Real-shoot testing on Windows and Linux** hasn't been done yet, and reports are welcome.
- **Speed:** about 0.16 s per photo for 24–33-megapixel JPEGs on a 10-core Apple Silicon Mac, so a 1,000-photo shoot takes under 3 minutes. Everything runs on the CPU, on several cores at once.

## Project layout

```text
main.py                  analyse a folder
run_dashboard.py         start the tool (home page in your browser)
config.yml               reject-rule thresholds
src/culler/ai/           sharpness, faces and expressions, bursts, reject rules
src/culler/engine/       pipeline, previews, ingestion, export, caching
src/culler/dashboard/    local web dashboard (FastAPI + three HTML pages)
src/culler/ranking/      "rank by my picks" model
src/culler/taste/        taste library: your decisions from every shoot
scripts/                 evaluation and research scripts
tests/                   unit tests
docs/                    limitations, roadmap, architecture notes
```

## Contributing

Bug reports from real shoots are the most useful thing you can send. If the tool rejected a photo you wanted, or missed an obvious reject, please open an issue with:

- **The numbers:** shoot size, how many photos you kept, how many it rejected, and how many of your keeps ended up in `REJECT`.
- **What went wrong:** which rule fired, or which kind of reject it missed.
- **Example data, not photos:** the matching rows from `final_export.csv` (sharpness, face count, blink and smile values). Please don't attach client photos or file paths from your computer.

For development:

```bash
pip install -e ".[dev]"
pytest
ruff check src/ scripts/ tests/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Licence

MIT, see [LICENSE](LICENSE). Licences for the libraries and pretrained models used are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
