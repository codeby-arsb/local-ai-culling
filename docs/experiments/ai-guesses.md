# Experiment: the AI marks good photos, you correct it

**Status: not shipped.** The code is on this branch (`src/culler/cull/predict.py`, the guess overlay in `cull.html`). It works, but on real shoots it would make you do more clicks than culling yourself.

## The idea

The AI marks every photo "good" or "not good" before you see it. You only fix its mistakes, and after every few moments it retrains on your fixes.

## How it was tested

The test used the photographer's six finished shoots: 3,875 photos, 2,578 moments and 530 keeps. Each shoot was replayed moment by moment, in shooting order:

1. The AI guessed the moment, using what it learned from the *other five* shoots plus this shoot's corrections so far.
2. Its guess was compared with what the photographer actually kept.
3. The photographer's real decision was fed back as a correction before the next moment.

Scripts: [`replay.py`](replay.py) and [`variants.py`](variants.py). Both need CLIP vectors for the library photos, which are not in the repo.

## The bar it has to beat

Most moments have no keep, so a tool that marks nothing as good needs exactly one correction per keep: **530**. That's the same work as culling yourself. Guessing only saves work if it needs fewer corrections than that, which means more than about half of its "good" marks must be right.

## Results (all six shoots)

| Version | Corrections needed | Marked good | Right |
|---|---|---|---|
| Mark nothing (= cull yourself) | **530** | 0 | – |
| Random guesses | 982 | 592 | 12% |
| AI, never corrected | 879 | 547 | 18% |
| AI, corrected as you go (first version) | 868 | 634 | 23% |
| + at most one guess per moment, guess half as often | 644 | 236 | 26% |
| + stronger learning from this shoot | 632 | 224 | 27% |
| Similarity to photos already kept this shoot | 579 | 107 | 27% |

Corrections do help: the share of right guesses rises from 18% to 23–32%, and it finds 28% of keeps instead of 19%. The AI is about twice as good as random. But it is never right often enough to save work. Even the best version marks three wrong photos for every right one.

On 21 real moments from a new shoot (faculties), its pick of the frame to keep matched the photographer 7–8 times. A random frame matched about 7.

## Why

- **Which moments matter** is partly learnable. This is why "Pick for me" beats random.
- **Which frame of a burst** you'd keep comes down to tiny differences: an expression, a hand, timing. Face numbers and CLIP descriptions don't capture these. Earlier tests found eyes-open and sharpness to be coin flips here too.

## What would need to change

- A model that compares two near-identical frames directly, trained on many "this one, not that one" choices. Google's published approach used millions of such comparisons. Every swap in "Pick for me" and every cull decision now records these choices, so the data grows with use.
- Re-run `replay.py` as the library grows. Ship this mode only once it needs fewer corrections than marking nothing.

## Follow-up: picking the frame within a burst

Choosing the frame within a burst was the weak spot, so I tested it on its own. There are 258 bursts where the photographer kept exactly one frame. The score is how often the model ranks that frame first. Each shoot is scored using a model trained only on the other five. A random frame scores 107 (41%).

| What the model compares | Kept frame ranked first |
|---|---|
| Random frame | 107 (41%) |
| Whole-photo CLIP description, trained on "this frame, not that one" | 110–112 |
| Sharpest eyes (full-resolution face crop) | 105 |
| Sharpest face / whole photo / biggest face | 109 / 113 / 117 |
| Face measurements (sharpness, brightness, size, position) | 98–101 |
| Face numbers (smile, blink, gaze…) + aesthetic, trained on pairs | **138–140 (54%)** |
| + CLIP of a close-up of the main face | 142 |

**The photographer is very consistent.** They re-culled SAM weeks later, and in 24 of the 25 bursts where they had kept one frame, the re-cull included that same frame. So a learnable answer exists. The model reaches 54% against the photographer's 96%.

**Sharpness isn't how they choose.** Picking the sharpest eyes is no better than random. Expression (smile, eyes, brows) and overall look carry the signal.

**More shoots alone plateau.** Trained on 1, 2, 3, 4 and 5 shoots, it ranks the kept frame first 49%, 54%, 56%, 56% and 55% of the time. Each shoot gives about 80 "this, not that" choices. With these features, the model stops improving after about 250 choices.

Next steps: a model that looks at the two frames themselves rather than at a few numbers. Either a local vision-language model that compares frames without training, or a fine-tuned image model, which needs thousands of choices: roughly 25+ culled shoots.

Scripts: `frame_pairs.py`, `face_closeups.py`, `face_measures.py`, `frame_face_measures.py`, `frame_learning_curve.py`.
