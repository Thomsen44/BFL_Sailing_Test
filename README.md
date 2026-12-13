# maritime-flux-detect

**Question:** do FLUX.1 Kontext–generated adverse-weather images (fog, night, rough sea)
improve a YOLO26 ship detector on *real* footage?

**Status (2026-12-13): pipeline built and tested; experiment not yet run.** All code is
written and tested (unit tests and a 1-epoch CPU smoke test pass), but no
SeaShips training, FLUX generation or comparison has run yet: the environment that built it
had no GPU, no `BFL_API_KEY`, and could not reach `api.bfl.ai` or a SeaShips download
host. Every results section below says so instead of showing a number. Rule for this repo:
**every number comes from a run in this repo, with the command that produced it.**

## Summary

A fine-tuned `yolo26n.pt` on real SeaShips frames (baseline) is compared with the same model
and identical hyperparameters trained on real frames **plus** FLUX Kontext edits of ~300
training images in three adverse conditions. Edits whose ships moved are filtered out by a
label-consistency check before training. Both models are scored on the same held-out real
test set (never edited, never trained on), overall and split by condition.

## Pipeline

```mermaid
flowchart LR
    A[SeaShips VOC<br/>1920x1080, 6 classes] -->|prepare_data.py<br/>block split 70/15/15, seed 0| B[(train / val / test<br/>YOLO format)]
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

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # GPU torch for steps 3, 5, 6
cp .env.example .env                       # put BFL_API_KEY there; never commit it
export $(grep -v '^#' .env | xargs)

# 1. validate prompts on one image (writes data/kontext_check/)
python -m src.flux_augment --single path/to/boat.jpg --conditions fog night rough_sea

# 2. data  (SeaShips zip URL from the dataset authors; or extract to data/raw yourself)
python -m src.prepare_data --raw data/raw [--url <SeaShips zip url>]
yolo val model=yolo26n.pt data=configs/data.yaml split=test     # sanity check

# 3. baseline
python -m src.train --variant baseline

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
| CI: ruff + 11 unit tests + smoke test | **passed locally** (CPU, Python 3.13; CI targets 3.11). Smoke test = 1-epoch YOLO26n train/val on Ultralytics' 8-image `coco8` sample; it checks the stack runs, not accuracy |
| Step 1 Kontext prompt check | **not run**: no API key, `api.bfl.ai` unreachable. Prompts in `configs/flux_prompts.yaml` are untested |
| Step 2 data split sizes | **not run**: SeaShips not reachable from the build environment |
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
- **Real adverse test images are scarce in SeaShips** (mostly daytime coastal video). Without
  hand tags, `evaluate.py` labels test images with a brightness/contrast heuristic and marks
  `condition_tags=heuristic` in the output. The adverse subset may be small; report its size
  next to every number. The optional expedition set (`data/expedition_test/`, 100–150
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

**Not yet verified.** SeaShips (Shao et al., IEEE TMM 2018) is distributed by its authors for
research use. The exact terms were not checked because the authors' site could not be reached
from the build environment. Third-party mirrors (e.g. Roboflow Universe) list their own
licenses (MIT, CC BY 4.0), which may not match the original. **Do not publish trained weights,
dataset images or FLUX edits of them (README samples, Hugging Face Space) until the original
license is confirmed and recorded here.**
