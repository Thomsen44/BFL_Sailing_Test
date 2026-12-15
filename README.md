# maritime-flux-detect: using FLUX.1 Kontext as a label-preserving data engine

**Question:** can FLUX.1 Kontext [pro] turn clear-weather ship footage into fog, night and
rough-sea training images, *keeping the existing bounding-box labels valid*, and does that
help a YOLO26 ship detector on real footage?

This repo is the end-to-end answer from one person, one Colab GPU and one BFL API key: API
integration, prompt design, an automatic fidelity check on every edit, and a controlled
detection experiment. **Every number below comes from a run in this repo** and is copied from
a CSV in `results/` (run: `notebooks/run_pipeline.ipynb`, `main` at `0a5cb75`, 2026-12-14).

![One SMD frame edited by FLUX.1 Kontext [pro] with the three prompts](docs/img/kontext_prompt_check.png)
*Prompt check on one real frame (`MVI_0797_VIS_OB_f00000`). Night keeps the ship in place.
Rough sea keeps the scene but turns the ship to face the other way. Fog hides the ship almost
completely.*

## TL;DR

- **Integration works and is fast:** 255 successful Kontext edits, median 5.0 s end to end
  (0.3 s submit + 4.7 s generation), with async polling, retry/backoff, a content-addressed
  cache and a per-request log.
- **Fidelity depends strongly on the condition.** *Night* is the most geometry-faithful edit I saw:
  every ship stays in its box, now lit by deck lights. *Fog* is faithful when it is light and
  erases ships when it is dense. *Rough sea* often re-composes the scene: ships move,
  turn round or get replaced, so copied labels no longer fit.
- **My automatic filter was the weak link, not only the model.** A detector-based check
  dropped 93% of edits (235/252), including **100% of night edits**, yet the night images
  above keep every ship in place. The baseline detector simply can't see ships at night, so the
  check threw away exactly the hard examples augmentation is for.
- **Detection impact: inconclusive.** Only 17 edits reached training (0.6% of the train set).
  Overall test mAP50-95 moved 0.440 → 0.456, which one seed and 10 epochs cannot separate from noise.
- **Credits ran out mid-run** (642 × HTTP 402). Lesson: check the balance before a run, stop on
  the first 402.

## 1. Why Kontext for this job

Detection data is expensive because of the *labels*, not the pixels. Text-to-image models can
make a foggy harbour, but then someone must draw every box again. Kontext is an
**instruction-based editor**: it takes a real frame plus "make it foggy" and is meant to keep
the composition. If the ships stay where they were, the dataset's existing boxes transfer for free,
and one labelled frame becomes four.

So the whole project rests on one testable property: **does Kontext keep geometry while
changing appearance?** The rest of this README measures that.

## 2. Integrating the API (`src/flux_augment.py`)

| concern | what the client does |
|---|---|
| async jobs | `POST /v1/flux-kontext-pro` (header `x-key`) → poll the returned `polling_url` every 1.5 s until `Ready` → download `result.sample` right away (signed URLs expire after ~10 min) |
| failures | treats `Error`, `Failed`, `Request Moderated`, `Content Moderated`, `Task not found` as terminal; exponential backoff with jitter on 429/5xx, honours `Retry-After` |
| reproducibility | fixed `seed: 42`, `aspect_ratio`, `output_format` in `configs/flux_prompts.yaml` |
| never pay twice | cache key = `sha256(image bytes, prompt, model, seed, aspect, format)`, atomic writes; reruns and Colab disconnects cost nothing |
| throughput | thread pool (`--workers 4`); `--dry-run` prints the plan without calling the API |
| observability | `results/flux_log.csv`: one row per request with status, submit / generate latency, retries, cache hit, cost estimate |
| secrets | `BFL_API_KEY` from env / Colab secrets only; `.env` is git-ignored |

Measured on this run (`results/flux_log.csv`): **255 edits ok**, median **0.3 s submit**,
**4.7 s generation**, **5.0 s total**, max 65.8 s (with backoff after 429s); retries mean 0.5,
max 6. Failures: **642 × 402 "Insufficient credits"** and **6 × 429 "Rate limited: your credit
balance is low"**.

## 3. Prompt design (`configs/flux_prompts.yaml`)

Each prompt follows the Kontext pattern **change + what must not change**:

> *Add dense sea fog to this scene, reducing visibility and washing out distant colors to
> grey.* **Keep every ship exactly where it is, with the same size, shape, orientation and
> count. Do not add, remove or move any vessel. Keep the camera framing identical.**

Night and rough sea use the same preservation clause with a different first sentence. Before
spending on the full batch I ran one frame through all three prompts (`--single`, image at the
top). That single check already showed all three behaviours that the full run confirmed.

## 4. What Kontext actually did

The overlays below draw the **original ground-truth boxes, copied unchanged** onto each edit.
Green means the label check kept the edit; red means it dropped it. The caption gives the check's result for that image.

**Onboard frame `MVI_0799_VIS_OB_f00020`, 2 ships**

![Fog, night and rough-sea edits of MVI_0799 frame 20 with copied GT boxes](docs/img/kontext_mvi0799_f20.jpg)

- *Fog:* both ships stay inside their boxes; kept.
- *Night:* both ships are still exactly inside their boxes, lit by deck lights, but the baseline
  predicted **zero** boxes, so the check dropped it. The fault here is in the check, not in the edit.
- *Rough sea:* both ships moved up and to the left, and the ferry shrank. The boxes no longer
  fit, so dropping it was correct.

**Onshore haze frame `MVI_1448_VIS_Haze_f00000`, 7 ships**

![Fog, night and rough-sea edits of MVI_1448 frame 0 with copied GT boxes](docs/img/kontext_mvi1448_f0.jpg)

- *Fog:* all seven ships stay inside their boxes. (The source is already a haze recording,
  so the edit changes little.) The baseline matched 5 of 7; the two misses are the smallest, most distant
  boats, so the "every box" rule dropped a good edit.
- *Night:* again every ship stays in place; zero predictions; dropped.
- *Rough sea:* Kontext re-composed the scene. The horizon dropped, the anchored ships were
  replaced by a few different ones, and **0 of 7 boxes** fit. This is a correct rejection.

These are three frames inspected by eye, not a measured rate. They match the per-condition
numbers below, though, and they show *why* the numbers look the way they do.

## 5. Measuring fidelity at scale (`src/verify_labels.py`)

To filter 252 edits automatically, the baseline detector runs on each edit, and the edit is
kept only if **every** copied GT box gets a one-to-one prediction at IoU ≥ 0.6
(`results/label_check_summary.csv`):

| condition | edits | kept | drop rate | GT boxes matched | predicted boxes per GT box |
|---|---:|---:|---:|---:|---:|
| fog | 84 | 15 | 82.1% | 36.4% | 0.74 |
| night | 83 | 0 | 100% | 0% | 0.00 |
| rough sea | 85 | 2 | 97.6% | 5.3% | 0.68 |
| all | 252 | 17 | 93.3% | | |

**What I learned:** a detector trained on daylight frames is a poor judge of night or fog
images. It mixes up two separate failures, *"Kontext moved the ship"* and *"the detector
can't see the ship in the new condition"*, and the second one is exactly the gap the augmentation
is meant to close. A better filter compares **geometry, not recall**. Two options are
structure similarity or edge/optical-flow agreement inside and around each box between source
and edit, which would keep the night edits and still catch the rough-sea re-compositions.

## 6. Did it help the detector?

Baseline = `yolo26n.pt` fine-tuned on real SMD frames. Augmented = the same config
(10 epochs, imgsz 640, batch 16, seed 0, `configs/train.yaml`, checked equal before training)
on real frames **plus the 17 verified edits**. Both are scored on the same held-out, real-only
test set (`results/comparison.csv`):

| subset | frames | model | mAP50 | mAP50-95 | precision | recall |
|---|---:|---|---:|---:|---:|---:|
| all | 667 | baseline | 0.8013 | 0.4402 | 0.7916 | 0.7521 |
| all | 667 | augmented | 0.8053 | 0.4560 | 0.7822 | 0.7578 |
| haze | 68 | baseline | 0.7090 | 0.3560 | 0.8477 | 0.6206 |
| haze | 68 | augmented | 0.6306 | 0.3748 | 0.5990 | 0.5676 |

**Inconclusive, and I report it that way.** Seventeen images (0.6% of 2,795) is too small a change
to attribute anything to FLUX with one seed and 10 epochs; the haze row is a single test video.
The experiment design is sound. What it lacked was augmentation volume, and the filter in section 5 caused most of that shortfall.

## 7. What I'd tell a customer (and BFL)

Practical guidance from this run for teams using Kontext as a label-preserving augmenter:

1. **Pick conditions by how they change the image.** Lighting and atmosphere changes (night, light fog) keep
   geometry. Changes that make the model redraw the scene (rough sea, waves) move objects. Validate a
   handful of frames per condition before a batch, as in section 3.
2. **Verify geometry, not detector recall,** or you will throw away the hardest and most valuable edits.
3. **Dense fog erases small, distant objects.** That can be realistic, but the labels must then be
   removed, not copied.
4. **Budget guard rails:** check the credit balance before a batch, stop on the first 402, and
   shuffle the job order so a partial run still covers the whole dataset. This run processed
   files in sorted order, so its 252 edits came from only 8 of 27 training videos.
5. **Aspect ratio:** requesting 16:9 returned 1392×752 (≈1.85:1); the frame is stretched
   uniformly, so normalised labels survive, but it is worth knowing.

Product ideas this run suggests: a *strength / density* control for atmospheric edits, and
an optional **geometry lock** (e.g. passing boxes or a mask as "do not move") would make Kontext
a direct fit for synthetic training-data pipelines. BFL's docs now mark FLUX.1 Kontext [pro]
as legacy and point to **FLUX.2 [pro]**; the endpoint is a config value, so the same pipeline
and the same fidelity check can compare the two models directly.

## 8. Next run

- Replace the detector-recall filter with a geometry check (section 5); expected to recover
  most night and light-fog edits.
- Shuffle jobs, pre-check credits, cover all 27 training videos.
- Full 100 epochs, 3+ seeds per model, so the spread between seeds is known.
- Try FLUX.2 [pro] on the same frames with the same prompts.
- Add the hand-labelled sailing-expedition test set (real adverse footage).

## Pipeline

```mermaid
flowchart LR
    A[SMD videos + .mat GT<br/>VIS onshore / onboard] -->|prepare_data.py<br/>every 5th frame, per-video split<br/>stratified clear/haze, seed 0| B[(train / val / test<br/>YOLO format)]
    B -->|train.py baseline| C[baseline best.pt]
    B -->|~300 train imgs| D[flux_augment.py<br/>Kontext pro: fog, night, rough_sea<br/>submit → poll → download<br/>cache + backoff + cost log]
    D --> E[(data/synthetic<br/>labels copied)]
    E -->|verify_labels.py<br/>all GT boxes matched IoU≥0.6| F[(data/synthetic_verified)]
    C --> F
    B --> G[train.py augmented<br/>real + verified synthetic<br/>same configs/train.yaml]
    F --> G
    C --> H[evaluate.py<br/>real test only<br/>overall / clear / adverse / expedition]
    G --> H
    H --> I[results/comparison.csv]
```

| file | role |
|---|---|
| `src/prepare_data.py` | SMD videos + `.mat` GT → YOLO frames (every Nth frame), split **per video** stratified by condition (no near-duplicate leakage), writes `configs/data.yaml`, `configs/test_conditions.csv`, `results/split_sizes.csv`; `--dataset seaships` keeps the VOC path |
| `src/flux_augment.py` | Kontext edits. Async submit + poll, exponential backoff with jitter on 429/5xx (honours `Retry-After`), content-addressed cache `sha256(image, prompt, model, seed, …)`, atomic cache writes, thread pool, per-request log (`results/flux_log.csv`: status, submit/generate latency, retries, cost estimate). Flags `--limit --conditions --dry-run --single` |
| `src/verify_labels.py` | runs the baseline on every edit, keeps it only if every GT box gets a one-to-one prediction match with IoU ≥ 0.6; drop rate per condition → `results/label_check*.csv` |
| `src/train.py` | `--variant baseline|augmented`; both read `configs/train.yaml`; only the `train:` data entry differs; writes `results/<variant>_metrics.csv` (test split) |
| `src/evaluate.py` | both models on the same real test set: all, per condition, clear vs adverse, expedition set if present; sample predictions in `results/samples/` |
| `app/demo.py` | Gradio upload → boxes (Spaces-ready, `MODEL_PATH` env var) |
| `tests/` | unit tests (SMD/VOC conversion, per-video split, IoU matching, FLUX client against a fake HTTP session: backoff, poll, moderation, cache, dry-run) + smoke test |

## Reproduce

**Easiest: Colab.** Open `notebooks/run_pipeline.ipynb` in Colab (GPU runtime), add the
`GITHUB_TOKEN` and `BFL_API_KEY` secrets, point `SMD_DRIVE` at the dataset on Drive and run
all cells. Checkpoints, results and the FLUX cache are kept on Drive, so a disconnected
session resumes where it stopped; FLUX spending only starts after you set `RUN_FLUX = True`.

**Or by hand:**

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # GPU torch for steps 3, 5, 6
cp .env.example .env                       # put BFL_API_KEY there; never commit it
export $(grep -v '^#' .env | xargs)

# 1. validate prompts on one image (writes data/kontext_check/)
python -m src.flux_augment --single path/to/boat.jpg --conditions fog night rough_sea

# 2. data: extract SMD to data/raw/SMD (folders VIS_Onshore/, VIS_Onboard/, NIR/,
#    each with Videos/ and ObjectGT/). One class "vessel" by default; --classes types
#    keeps ferry / vessel-ship / speed boat / boat / kayak / sail boat.
python -m src.prepare_data --raw data/raw/SMD [--every 5] [--classes vessel]
yolo val model=yolo26n.pt data=configs/data.yaml split=test     # sanity check

# 3. baseline
python -m src.train --variant baseline          # add --resume after a disconnect

# 4. FLUX edits (check the plan first; reruns are free thanks to the cache)
python -m src.flux_augment --dry-run --limit 300
python -m src.flux_augment --limit 300 --conditions fog night rough_sea

# 5. label check
python -m src.verify_labels --weights runs/baseline/weights/best.pt

# 6. experiment
python -m src.train --variant augmented
python -m src.evaluate --weights baseline=runs/baseline/weights/best.pt \
                                 augmented=runs/augmented/weights/best.pt \
                       [--conditions-csv configs/test_conditions.csv]

# 7. demo
MODEL_PATH=runs/augmented/weights/best.pt python app/demo.py
```

Tests: `ruff check . && pytest` (CI runs the same on every push).

## Full results

Run: Colab GPU, `notebooks/run_pipeline.ipynb` with `EPOCHS = 10` (written into
`configs/train.yaml`; both `results/*_run.json` files record the identical config: `yolo26n.pt`,
10 epochs, imgsz 640, batch 16, seed 0, deterministic). Single run, single seed.

### Data (`results/split_sizes.csv`, `results/smd_videos.csv`)

40 SMD videos with object ground truth (36 onshore, 4 onboard; onboard videos `MVI_0789`, `0795` and `0804` ship
with horizon ground truth only and were skipped), every 5th frame, one class `vessel`, split by whole video:

| split | videos | frames | boxes | of which haze |
|---|---:|---:|---:|---|
| train | 27 | 2,778 | 19,797 | 1 video, 121 frames |
| val | 6 | 640 | 3,702 | 1 video, 88 frames |
| test | 7 | 667 | 4,848 | 1 video (`MVI_1452_VIS_Haze`), 68 frames |

### Detection on the real test set (`results/comparison.csv`)

| subset | frames | model | mAP50 | mAP50-95 | precision | recall |
|---|---:|---|---:|---:|---:|---:|
| all | 667 | baseline | 0.8013 | 0.4402 | 0.7916 | 0.7521 |
| all | 667 | augmented | 0.8053 | 0.4560 | 0.7822 | 0.7578 |
| clear | 599 | baseline | 0.8119 | 0.4510 | 0.7898 | 0.7717 |
| clear | 599 | augmented | 0.8197 | 0.4641 | 0.7871 | 0.7762 |
| haze | 68 | baseline | 0.7090 | 0.3560 | 0.8477 | 0.6206 |
| haze | 68 | augmented | 0.6306 | 0.3748 | 0.5990 | 0.5676 |

Condition tags come from the recording names (`condition_tags=filename`). "Haze" is one test
video, so its row is a case study of 68 correlated frames, not a benchmark. The expedition set
was not provided, so there is no row for it.

**Reading:** the augmented model's training set differs by 17 fog / rough-sea images (0.6%),
all from two onboard videos. Changing the training set at all also changes data order and
augmentation draws, so some difference is expected even with no real effect. This run has no
repeat seeds to measure that spread, so it cannot say whether FLUX helped.

### FLUX Kontext edits (`results/flux_log.csv`)

| | count |
|---|---:|
| images planned | 300 (× 3 conditions = 900 requests) |
| successful edits | 255 (3 prompt check + 252 full run: 84 fog, 83 night, 85 rough sea) |
| failed: HTTP 402 "Insufficient credits" | 642 |
| failed: HTTP 429 "Rate limited: your credit balance is low" | 6 |

Latency of successful edits (submit → result `Ready`, polled every 1.5 s): median 4.7 s
generation and 0.3 s submit; median total 5.0 s, max 65.8 s, which includes backoff after 429s
(at most 6 retries on one request, mean 0.5).

**Cost:** 255 billed edits. `usd_per_image` was left unset, so `flux_log.csv` logs $0; the actual
spend is on the BFL dashboard and is not recorded here.

### Label check (`results/label_check_summary.csv`, `results/label_check.csv`)

Keep an edit only if the baseline matches every ground-truth box with IoU ≥ 0.6:

| condition | edits | kept | drop rate | GT boxes matched | predicted boxes per GT box |
|---|---:|---:|---:|---:|---:|
| fog | 84 | 15 | 82.1% | 36.4% | 0.74 |
| night | 83 | 0 | 100% | 0% | 0.00 |
| rough sea | 85 | 2 | 97.6% | 5.3% | 0.68 |
| all | 252 | 17 | 93.3% | | |

All 17 kept edits come from onboard videos `MVI_0799` (15) and `MVI_0801` (2).

## What didn't work / known limits

- **Credits ran out mid-run, and the run processed images in alphabetical order.** So the
  252 edits came from only 8 of the 27 training videos (the alphabetically first ones). The
  client also kept submitting after the first 402, producing 642 failed requests. Fixes:
  check the balance before starting, stop on the first 402, and shuffle the job order so a
  partial run still covers every video.
- **The label check is biased toward easy edits, and the run shows it.** It keeps an edit only
  if the *baseline* finds every ship. On night edits the baseline predicted no box at all
  (0 predictions for 420 ground-truth boxes), so 100% of night edits were dropped whether or
  not Kontext kept the ships in place. The fog and rough-sea drops mix both causes too. The
  check therefore removed exactly the hard examples augmentation is meant to add. Before the
  next run, look at a sample of dropped edits by eye to separate "ship moved" from "baseline
  can't see it". A follow-up worth doing: run
  the check with the baseline on the *original* image as a reference, or compare boxes by
  geometry (SSIM / optical flow around each box) instead of detector recall.
- **The real adverse test set is small.** SMD's adverse footage is a handful of `_Haze`
  recordings. `prepare_data.py` splits by whole video and stratifies by condition, so haze
  appears in train, val and test, but in this run the haze test subset is one video
  (68 frames). Report its
  frame count next to every haze number, and treat it as a case study, not a benchmark.
  `NIR` recordings are a different sensor (near-infrared), so they are off by default
  (`--sources` adds them) and are not counted as "night".
- **Frames from one video are highly correlated.** Keeping every 5th frame of 30 fps video
  still yields near-duplicates, which inflates the frame count without adding much
  information. The split is per video, so this cannot leak between train and test.
- **10 epochs and one seed.** Enough to show the pipeline works end to end, not to compare
  models whose training sets differ by 0.6%. A fair test needs the full 100 epochs and several
  seeds per model, so the spread between seeds is known.
- **No expedition set.** The optional expedition set (`data/expedition_test/`, 100–150
  hand-labelled frames from my own sailing footage) is the real adverse test. **Not provided
  yet; the evaluation runs without it.**
- **Kontext output resolution.** With `aspect_ratio: "16:9"` requested, the edits came back
  at 1392×752 (≈1.85:1, about 1 MP), not 1920×1080. Kontext stretches the whole frame, so
  normalised YOLO labels still line up (see the fog and night overlays above), but it is
  worth knowing before you copy labels from a 16:9 source.
- **Model version.** BFL's docs now list FLUX.1 Kontext [pro] as a legacy editing model and
  point new integrations to FLUX.2 [pro]. The endpoint is a config value, but FLUX.2's request
  body may differ; check before switching.

## Dataset and terms of use

**Purpose.** This is a non-commercial research and portfolio project. It tests whether
FLUX.1 Kontext edits can augment an image dataset with useful training data. No part of it is a
product, and nothing here is offered for commercial use.

**Data.** The [Singapore Maritime Dataset (SMD)](https://sites.google.com/site/dilipprasad/home/singapore-maritime-dataset)
by D. K. Prasad et al. As far as I could find, neither the downloaded copy nor the dataset page states a license, so no
explicit license terms are recorded here. If you use SMD, cite its authors:

> D. K. Prasad, D. Rajan, L. Rachmawati, E. Rajabally and C. Quek, "Video Processing From
> Electro-Optical Sensors for Object Detection and Tracking in a Maritime Environment: A Survey,"
> *IEEE Transactions on Intelligent Transportation Systems*, vol. 18, no. 8, pp. 1993–2016, 2017.

**What this repo contains from SMD:** only the illustration images in `docs/img/` (one source
frame and its FLUX edits in the prompt-check screenshot, and FLUX edits of two further frames
with their boxes drawn on), plus frame file names in `results/*.csv`. It contains **no dataset
videos, frames or annotation files, and no trained weights**. To reproduce, download SMD from
its authors. If you are a rights holder and want an image removed, please open an issue.

(SeaShips, the alternative `--dataset seaships` path, was not used in any run here.)

## License

The code in this repository is released under the [MIT License](LICENSE). The MIT license
covers the code only. It does not cover the SMD-derived images in `docs/img/` or the dataset itself (see above).
