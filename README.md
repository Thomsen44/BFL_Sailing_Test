# maritime-flux-detect

**Question:** do FLUX.1 Kontext–generated adverse-weather images (fog, night, rough sea)
improve a YOLO26 ship detector on *real* footage?

**Status (2026-12-14): first full run done; result inconclusive.** One end-to-end run on a
Colab GPU (`notebooks/run_pipeline.ipynb`, `main` at commit `d647f70`, 10 epochs per model).
Only **17 FLUX edits survived the label check**, so the augmented model differs from the
baseline by 17 images out of 2,795 (0.6%). The differences between the two models are small and
mixed, and this run cannot attribute them to FLUX. See [Results](#results). Rule for this repo:
**every number comes from a run in this repo, with the command that produced it.** All numbers
below are copied from the CSV files in `results/`.

## Summary

Dataset: **Singapore Maritime Dataset (SMD)**, the brief's fallback to SeaShips. It has
video with per-frame boxes and real hazy recordings (`*_Haze`), so the
"adverse" test subset is real footage, labelled by the dataset authors' own recording names.

A fine-tuned `yolo26n.pt` on real SMD frames (baseline) is compared with the same model
and identical hyperparameters trained on real frames **plus** FLUX Kontext edits of
training frames in three adverse conditions (fog, night, rough sea). Edits whose ships moved
are filtered out by a label-consistency check before training. Both models are scored on the
same held-out real test set (never edited, never trained on), overall and split by condition.

**What the first run showed:**
- Overall, the augmented model scored slightly higher (mAP50 0.801 → 0.805,
  mAP50-95 0.440 → 0.456). On the one real haze test video it was mixed: mAP50 dropped
  (0.709 → 0.631) while mAP50-95 rose (0.356 → 0.375). With 17 extra images, one seed and
  10 epochs, these gaps are within what a rerun could plausibly change, so they are not
  evidence either way.
- The label check dropped **93% of edits** (235 of 252): 82% of fog, 98% of rough-sea and
  **100% of night**. The baseline found no ship at all in any night edit, so the night drop
  measures the detector's blindness at night as much as Kontext's fidelity.
- The FLUX step stopped early: the account ran out of credits after 255 successful edits,
  and 648 requests failed (402 "Insufficient credits", 6× 429).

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
| `src/prepare_data.py` | download / convert VOC → YOLO, seeded **block** split (consecutive frames stay in one split to avoid near-duplicate leakage), writes `configs/data.yaml`, `results/split_sizes.csv` |
| `src/flux_augment.py` | Kontext edits. Async submit + poll, exponential backoff with jitter on 429/5xx (honours `Retry-After`), content-addressed cache `sha256(image, prompt, model, seed, …)`, atomic cache writes, thread pool, per-request log (`results/flux_log.csv`: status, submit/generate latency, retries, cost estimate). Flags `--limit --conditions --dry-run --single` |
| `src/verify_labels.py` | runs the baseline on every edit, keeps it only if every GT box gets a one-to-one prediction match with IoU ≥ 0.6; drop rate per condition → `results/label_check*.csv` |
| `src/train.py` | `--variant baseline|augmented`; both read `configs/train.yaml`; only the `train:` data entry differs; writes `results/<variant>_metrics.csv` (test split) |
| `src/evaluate.py` | both models on the same real test set: all, per condition, clear vs adverse, expedition set if present; sample predictions in `results/samples/` |
| `app/demo.py` | Gradio upload → boxes (Spaces-ready, `MODEL_PATH` env var) |
| `tests/` | unit tests (VOC conversion, split, IoU matching, FLUX client against a fake HTTP session: backoff, poll, moderation, cache, dry-run) + smoke test |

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

## Results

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
  hand-labelled frames from Tom's sailing footage) is the real adverse test. **Not provided
  yet; the evaluation runs without it.**
- **Kontext output resolution.** Kontext returns ~1 MP at the requested aspect ratio
  (16:9 here), not 1920x1080. YOLO labels are normalised so they still apply, but if the
  returned aspect ratio rounds slightly off 16:9 the boxes shift by a pixel or two. The
  IoU ≥ 0.6 check absorbs that.
- **Model version.** BFL's docs now list FLUX.1 Kontext [pro] as a legacy editing model and
  point new integrations to FLUX.2 [pro]. The endpoint is a config value, but FLUX.2's request
  body may differ; check before switching.

## Dataset license

**Not yet verified.** The Singapore Maritime Dataset is distributed by its authors for
research use; its exact terms have not been checked yet, and the downloaded copy contains no
license file. (SeaShips, the alternative `--dataset seaships` path, is unverified too.) **Do not publish trained weights,
dataset images or FLUX edits of them (README samples, Hugging Face Space) until the original
license is confirmed and recorded here.**
