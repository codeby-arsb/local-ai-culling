# Local AI Culling

[![CI](https://github.com/codeby-arsb/local-ai-culling/actions/workflows/ci.yml/badge.svg)](https://github.com/codeby-arsb/local-ai-culling/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Choose a folder of photos, say how many you need, and get a varied set to check. It runs on your own computer, learns from the photos you kept on earlier shoots, and never uploads, moves or changes your originals.

![Twenty photos picked from a 1,379-photo shoot, with the rest shown below](docs/screenshots/your_top_20.jpg)

## Why this exists

After a shoot you come home with anywhere from 500 to 6,000 photos, and most of the evening goes into flicking through near-identical frames to find the ones worth editing. Cloud culling services speed that up, but they want your clients' photos on their servers.

This is an attempt to do the work locally. It is built by a photographer on their own shoots, and the numbers on this page come from comparing its picks with the photos they had actually kept.

## Quick start

You need Python 3.11 or newer.

```bash
git clone https://github.com/codeby-arsb/local-ai-culling.git
cd local-ai-culling
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
pip install -r requirements-aesthetic.txt   # recommended, see below
```

Start it. The page opens in your browser:

```bash
python run_dashboard.py
```

The first shoot downloads two small face models. With the recommended extra it also downloads a 1.7 GB image model and keeps 0.6 GB of it. That model tells the tool what each photo shows, which is what finds similar photos and makes the picks better. It needs an Apple Silicon or NVIDIA GPU to run at a sensible speed. Without it everything still opens, but the picks are weaker.

**Optional, for Macs with Apple silicon:** a larger model that looks at people's expressions. It needs 26 GB free for the download, keeps 5.6 GB, and was tested on a Mac with 16 GB of memory.

```bash
pip install -r requirements-emotion.txt
python -m culler.ai.emotion --setup
```

It looks again at the most promising fifth of a shoot (at least 100 photos) at the end of the analysis: how well people carry an expression, and a short culling checklist, such as whether the main face is sharp and how the worst-looking person in a group looks. On an M5, 100 photos take about four minutes.

## A walk through one shoot

The screenshots show a real shoot of 1,379 RAW photos, taken over two days.

### 1. Choose a folder

![The home page with a button to choose a folder and a list of earlier shoots](docs/screenshots/home.jpg)

JPEG, PNG and RAW (`.arw`, `.cr2`, `.cr3`, `.nef`, `.dng`) all work, also from an external drive. You can watch the progress, stop it, or close the page and come back. Earlier shoots stay in the list.

### 2. See what the tool thinks

![Photos split into good ones above and not good ones below](docs/screenshots/good_and_not_good.jpg)

The shoot opens split in two: **Good** (at most a third of it, one photo per scene) and **Not good**. Drag any photo it got wrong up or down. Photos with a clear fault are among the not good ones with a reason: blurry, eyes closed, too dark or too bright. Blurry ones with a face in them come first, under **Check these**, because that is where good photos are most often set aside by mistake. With the expression model, a soft or closed-eyes photo that shows a real moment at the right instant, such as a laugh or someone moving, is sorted like any other photo instead.

Click a photo to see it large next to the others of the same scene, with faces enlarged, and choose the better frame:

![A pick next to five similar photos, with close-ups of both faces under each](docs/screenshots/check_picks.jpg)

Press `M` there to see similar photos from the whole shoot and add any of them with a click:

![More like this: a group photo above a grid of similar ones to add](docs/screenshots/more_like_this.jpg)

### 3. Say how many you need

![The best photos, best first, with the number to change below](docs/screenshots/your_top_20.jpg)

Type a number at the bottom to get the best ones, best first, with as much variety as it can. Change the number and the photos follow. Take one out and the next best comes in; drag one in and it stays.

### 4. Use them

![Copying the set to a folder with star ratings, or starring the RAW files where they are](docs/screenshots/use_photos.jpg)

Copy your top photos, or all the good ones, to a folder, with a star rating if you like, and import that folder into Lightroom or another app. RAW files can also be starred where they are, through a small `.xmp` file beside each one. An `.xmp` file from another app is never overwritten. The ratings have been checked with ExifTool but not yet inside Lightroom itself.

### Teach it your taste

A new installation knows nothing about you. The quickest way to change that is a shoot you have already culled: open it here, choose **Already culled this shoot?**, and point it at a folder with copies of the photos you kept. It first tells you how many of its own picks you had kept, then learns from the whole shoot.

Copies must have the same file names as the originals, although the type can differ (a JPEG export of a RAW file is fine). Include every keeper, because any photo that isn't in the folder counts as not kept.

The copies take space. `python scripts/keeps_to_csv.py path/to/shoot path/to/keeps` writes their names and stars to a `keeps.csv` in the keeps folder, which works just as well for teaching. It deletes nothing, and tells you which copies hold something the originals don't, such as Lightroom edits.

### Or cull it yourself

![Four frames of one burst together, with a close-up of each face](docs/screenshots/cull_by_moment.jpg)

**Start culling** shows one moment at a time: every frame of a burst together. Press the number of the frame you want and the rest are set aside. No AI hints appear here. In 258 bursts where the photographer kept one frame, the one with the wider open eyes was the keeper 51% of the time and the sharper face 50%, so a hint would have been a coin flip.

| Key | Action |
| :---: | :--- |
| `1` to `9` | Keep that frame, set the others aside, go on |
| `Shift` + number, then `Enter` | Keep several |
| `X` / `A` | Keep none / keep all |
| `Z` | Zoom every frame to the same spot; the mouse moves them together |
| `M` | More like this (while checking picks) |
| `U` | Undo |
| `←` `→` | Look around without deciding |
| `F` | Finish |

If you kept too many, the finish screen can narrow your keepers down to a number you choose.

## How good are the picks?

Expect a first draft. The test replays seven shoots the photographer had already culled. For each one, the tool picks 20 photos using only what it learned from the other six:

| | Picks the photographer had kept |
| :--- | :---: |
| Learned from six earlier shoots | 51 of 140 |
| General "looks good" score, nothing learned | 35 of 140 |

A miss is often a near-twin of a keeper. On one of those shoots, the newest, 9 of the 20 picks were keeps and 4 more were almost identical to one. Picking 20 at random would have found about 4 keeps.

The optional expression model improves this. In a second test on the same seven shoots, where the tool had one shoot less to learn from, 56 of 140 picks were keepers with it and 44 without. Four shoots got better, two stayed the same, and one, a set of portraits of one person, lost a keeper.

The fairest test so far is four newer shoots the tool had never learned from, sorted by the same photographer into keeps and rejects. It picked as many photos as the photographer had kept, 101 in all:

| | Keeps | Rejects |
| :--- | :---: | :---: |
| Picking at random | about 25 | about 15 |
| Without the expression model | 46 | 12 |
| With the expression model and its checklist | 50 | 9 |

The gains are small and uneven: 27 of 42 on an indoor event, but 1 of 8 on a small festival shoot.

What we know about its limits:

- Choosing between near-identical frames is its weakest skill. With the expression model it compares every frame of the most promising bursts, which chose the kept frame in 11 of 12 bursts on newer shoots against 7 without. That is too few to be sure.
- Swapping single picks teaches it little: in the same test that gave 35 to 40 of 140, depending on the method. Whole culled shoots are what help.
- It has learned from one photographer so far. Your results may differ, and [reports](#contributing) are the most useful thing you can send.
- Nobody has timed it against another way of culling yet. The start screen has a "Compare with your usual way" option for that.

### Photos set aside by mistake

| Shoot | Type | Photos | Keeps | Rejected | Keeps wrongly rejected | Ranking after 16 picks (AUC, keeps in top 30%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| A | Candid portraits | 237 | 42 | 4 (1.7%) | 0 | AUC 0.70, 58% |
| B | Group portraits | 108 | 38 | 4 (3.7%) | 0 | AUC 0.58, 35% |
| C | Event, a few RAW files | 720 | 52 | 33 (4.6%) | 0 | AUC 0.61, 48% |
| D (held-out test) | Travel, two cameras | 1,307 | 268 | 88 (6.7%) | 8 | AUC 0.55, 35% |

The blur rule was tuned on shoots A to C, so shoot D, kept aside until the rules were frozen, is the honest test: 8 of the 88 photos it set aside were keepers. The photographer went through all 41 set aside on A to C and would have thrown each of them out.

These numbers are for the rules alone. The expression model then brings back candid photos that look alive and well timed: 5 of the 8 keepers of shoot D, together with 18 other photos. It also brings back 10 of the 41 from A to C, so a few bad ones return to the sorting too.

## How it works

```mermaid
graph TD
    A[Read photos and EXIF] --> B[Make previews]
    B --> C[Sharpness and brightness]
    B --> D[Faces, blinks, smiles<br/>YuNet + MediaPipe]
    B --> E[What the photo shows<br/>CLIP, optional]
    C --> F[Group bursts and set aside clear faults]
    D --> F
    E --> G
    F --> G[Your browser, on this computer]
    F --> I[Expressions in the best photos<br/>PortraitAes, optional]
    I --> G
    H[(Taste library:<br/>what you kept before)] --> G
    G --> H
```

A pick is scored by its faces and by what it shows, both compared with what you kept on earlier shoots. With the expression model, how well the people carry an emotion counts too. The set takes one photo per scene first (a burst, or photos taken within 30 seconds that look alike) and avoids photos that look alike.

### The three reject rules

All thresholds live in [`config.yml`](config.yml).

1. **Soft everywhere** (`Much softer than neighbouring shots`). Sharpness is measured on the central half of the frame and on the sharpest parts of an 8×8 grid. Each is compared with the 41 photos taken around it. A photo is rejected only when *both* are below 20% of their neighbours, so a sharp subject against a blurred background stays in `REVIEW`.
2. **Extreme exposure** (`Nearly black frame` / `Nearly white frame`). The average brightness is below 12 or above 245 on a 0–255 scale.
3. **Closed eyes on a single face** (`Eyes closed`). There is exactly one face, both eyes are closed (blink scores averaging at least 0.6, neither below 0.5), and the person isn't smiling. Photos with two or more faces are never rejected for blinking.

## Files and settings

Each shoot gets a folder in `Pictures/Local AI Culling`. Change the place with `shoots.folder` in [`config.yml`](config.yml).

```text
Pictures/Local AI Culling/<shoot>/
├── FINAL/               your set, when you copy it
├── KEEP/                everything you kept, when you copy that
├── REVIEW/, REJECT/     links to the originals, sorted by the analysis
├── final_export.csv     one row per photo: decision, reason, burst, faces
└── .internal/           previews and analysis data
```

`REVIEW/` and `REJECT/` use hardlinks, which take no extra space but only work when the photos are on the same drive, and never on exFAT. If they can't be made, the two folders stay empty and nothing else changes.

### The taste library

What you keep is remembered in one local file, `~/.local-ai-culling/taste.db`. A shoot is recognised by its photos, so renaming its folder doesn't make it count twice.

```bash
python -m culler.taste list                 # what it has learned from
python -m culler.taste forget "old_shoot"   # remove a shoot again
```

### Command line

Everything can be done without the home page:

```bash
python main.py -i path/to/shoot -o output --open              # analyse, then open it
python run_dashboard.py --output output                       # open it again later
python -m culler.taste import --output output --keeps path/to/keeps
```

To add the image model's data to a shoot you analysed without it:

```bash
python -m culler.ai.aesthetic --output output
```

Set `aesthetic: enabled: false` in `config.yml` to switch it off, or `true` to run it without a GPU (slow). For the expression model, use `python -m culler.ai.emotion --output output` and `emotion: enabled: false`.

The older grid view, with a photo inspector and "Rank by my picks", is still at `http://localhost:8000/grid`. [Known limitations](docs/KNOWN_LIMITATIONS.md) has the details on both.

## Privacy and network

- **The taste library stays on your computer.** `~/.local-ai-culling/taste.db` holds photo filenames, the shoot's folder name, seven face numbers per photo (smile, blink and so on), your decisions and, with the image model, 768 numbers describing what each photo shows. It holds no photos, previews or file paths. Set `taste: enabled: false` in `config.yml` to stop recording, or delete the file to start over.
- **Models are downloaded once.** These are the two face models (`face_detection_yunet_2023mar.onnx` and `face_landmarker.task`), plus the image model from Hugging Face and GitHub, and the expression model from Hugging Face, if you install those options. After that, analysis gives identical results with the network switched off.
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
- **Speed:** about 0.16 s per photo for 24–33-megapixel JPEGs on a 10-core Apple Silicon Mac, so a 1,000-photo shoot takes under 3 minutes. This part runs on the CPU, on several cores at once. The optional image model adds about 0.03 s per photo on an M-series GPU.

## Project layout

```text
run_dashboard.py         start the tool
main.py                  analyse a folder from the command line
config.yml               settings and thresholds
src/culler/ai/           sharpness, faces, bursts, image model, reject rules
src/culler/engine/       pipeline, previews, reading photos, export
src/culler/cull/         moments, the picked set, star ratings
src/culler/ranking/      scoring by taste
src/culler/taste/        the taste library
src/culler/dashboard/    the web pages and their server
tests/                   unit tests
docs/                    limitations, roadmap, architecture notes
```

## What's next

Better choices between similar frames, a reason shown with every pick, and an app you can install without a terminal. The [roadmap](docs/ROADMAP.md) has the rest, including ideas that were tested and dropped.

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
