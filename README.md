# maritime-flux-detect

**Question:** do FLUX.1 Kontext–generated adverse-weather images (fog, night, rough sea)
improve a YOLO26 ship detector on *real* footage?

**Status (2026-12-14): pipeline built and tested; experiment not yet run.** All code is
written and tested (unit tests, SMD conversion tests and a 1-epoch CPU smoke test pass;
CI green on GitHub Actions), but no training, FLUX generation or comparison has run yet:
the environment that built it had no GPU, no `BFL_API_KEY`, could not reach `api.bfl.ai`,
and had none of the dataset's videos. Every results section below says so instead of showing a number. Rule for this repo:
**every number comes from a run in this repo, with the command that produced it.**

## Summary

Dataset: **Singapore Maritime Dataset (SMD)**, the brief's fallback to SeaShips. It has
video with per-frame boxes and real hazy recordings (`*_Haze`), so the
"adverse" test subset is real footage, labelled by the dataset authors' own recording names.

A fine-tuned `yolo26n.pt` on real SMD frames (baseline) is compared with the same model
and identical hyperparameters trained on real frames **plus** FLUX Kontext edits of ~300
training images in three adverse conditions. Edits whose ships moved are filtered out by a
label-consistency check before training. Both models are scored on the same held-out real
test set (never edited, never trained on), overall and split by condition.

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

| run | status |
|---|---|
| CI: ruff + unit tests + SMD tests + smoke test | **passed** on GitHub Actions (Python 3.11, CPU). Smoke test = 1-epoch YOLO26n train/val on Ultralytics' 8-image `coco8` sample; it checks the stack runs, not accuracy |
| Step 1 Kontext prompt check | **not run**: no API key, `api.bfl.ai` unreachable. Prompts in `configs/flux_prompts.yaml` are untested |
| Step 2 data split sizes | **not run on the real videos**. The converter was checked on one real SMD ground-truth file (`MVI_0801_VIS_OB_ObjectGT.mat`: 600 frames → 120 kept, 184 boxes) paired with a generated stand-in video, so box parsing is verified but the frames were not real |
| Step 3 baseline metrics | **not run**: needs data + GPU |
| Step 4 FLUX generation / cost | **not run** |
| Step 5 label-check drop rate | **not run** |
| Step 6 comparison table | **not run** |

When the runs happen, this section gets the tables from `results/baseline_metrics.csv`,
`results/label_check_summary.csv` and `results/comparison.csv`, with no hand-edited numbers.

### FLUX cost

Not measured yet. `flux_log.csv` records every request; the USD estimate uses
`usd_per_image` from `configs/flux_prompts.yaml`, which is deliberately left `null` until it is
filled in from bfl.ai/pricing on the day of the run. Cached reruns are logged at cost 0.

## What didn't work / known limits

- **Nothing has been measured yet** (see Status). The pipeline has only been checked on a
  40-image stand-in dataset made from coco8 images, to test code paths; those numbers are not
  results and are not in this repo.
- **The label check is biased toward easy edits.** It keeps an edit only if the *baseline*
  finds every ship. A correct but hard edit (a dark night frame) is dropped exactly like a
  bad edit where a ship moved. In the code-path test, a 1-epoch baseline rejected 100% of the
  (unchanged) stand-in edits. With a real baseline the drop rate will mix "Kontext moved the
  ship" with "baseline can't see in fog". Report it per condition. A follow-up worth doing: run
  the check with the baseline on the *original* image as a reference, or compare boxes by
  geometry (SSIM / optical flow around each box) instead of detector recall.
- **The real adverse test set is small.** SMD's adverse footage is a handful of `_Haze`
  recordings. `prepare_data.py` splits by whole video and stratifies by condition, so haze
  appears in train, val and test, but the haze test subset may be just one video. Report its
  frame count next to every haze number, and treat it as a case study, not a benchmark.
  `NIR` recordings are a different sensor (near-infrared), so they are off by default
  (`--sources` adds them) and are not counted as "night".
- **Frames from one video are highly correlated.** Keeping every 5th frame of 30 fps video
  still yields near-duplicates, which inflates the frame count without adding much
  information. The split is per video, so this cannot leak between train and test. The optional expedition set (`data/expedition_test/`, 100–150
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
