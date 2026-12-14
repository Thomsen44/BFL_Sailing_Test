"""Evaluate baseline and augmented weights on the same real test set, overall and per condition.

Conditions of real test images come from, in order of preference:
  1. --conditions-csv  (columns: image, condition[, method]); defaults to
     configs/test_conditions.csv, which prepare_data.py writes for SMD from the dataset's
     own recording names (method=filename). Hand tags work the same way (method=manual).
  2. a brightness/contrast heuristic (night = dark, haze = low contrast, else clear),
     written to results/test_conditions.csv with method=heuristic so it is never mistaken
     for ground truth.
If data/expedition_test/ exists (images/ + labels/), it is evaluated as an extra set.

Usage:
    python -m src.evaluate --weights baseline=runs/baseline/weights/best.pt \
                           augmented=runs/augmented/weights/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.common import CONFIGS, DATA, RESULTS, list_images, load_yaml

ADVERSE = {"night", "haze", "fog", "rough_sea", "rain"}


def heuristic_condition(path: Path, dark_v: float = 60.0, low_contrast: float = 35.0) -> str:
    from PIL import Image, ImageStat

    img = Image.open(path).convert("L").resize((320, 180))
    st = ImageStat.Stat(img)
    if st.mean[0] < dark_v:
        return "night"
    if st.stddev[0] < low_contrast:
        return "haze"
    return "clear"


def tag_conditions(images: list[Path], csv: Path | None) -> pd.DataFrame:
    if csv:
        df = pd.read_csv(csv)
        if "method" not in df:
            df["method"] = "manual"
        missing = {p.name for p in images} - set(df["image"])
        if missing:
            raise SystemExit(f"{len(missing)} test images have no tag in {csv}")
        return df[df["image"].isin({p.name for p in images})]
    return pd.DataFrame(
        {
            "image": [p.name for p in images],
            "condition": [heuristic_condition(p) for p in images],
            "method": "heuristic",
        }
    )


def subset_yaml(base: dict, name: str, images: list[Path], tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    lst = tmp / f"{name}.txt"
    lst.write_text("\n".join(str(p.resolve()) for p in images) + "\n")
    d = dict(base, test=str(lst.resolve()))
    out = tmp / f"{name}.yaml"
    out.write_text(yaml.safe_dump(d, sort_keys=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare detectors on the real test set")
    ap.add_argument("--weights", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--data", type=Path, default=CONFIGS / "data.yaml")
    default_tags = CONFIGS / "test_conditions.csv"
    ap.add_argument(
        "--conditions-csv", type=Path, default=default_tags if default_tags.exists() else None
    )
    ap.add_argument("--expedition", type=Path, default=DATA / "expedition_test")
    ap.add_argument("--imgsz", type=int, default=load_yaml(CONFIGS / "train.yaml")["imgsz"])
    ap.add_argument("--samples", type=int, default=6, help="sample prediction images per model")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    from ultralytics import YOLO

    base = load_yaml(a.data)
    test_dir = Path(base["path"]) / base["test"]
    test_imgs = list_images(test_dir)
    tags = tag_conditions(test_imgs, a.conditions_csv)
    RESULTS.mkdir(exist_ok=True)
    tags.to_csv(RESULTS / "test_conditions.csv", index=False)
    by_name = {p.name: p for p in test_imgs}
    tmp = DATA / "eval_subsets"

    subsets = {"all": test_imgs}
    for cond, g in tags.groupby("condition"):
        subsets[f"cond_{cond}"] = [by_name[n] for n in g["image"]]
    adverse = [by_name[n] for n in tags.loc[tags["condition"].isin(ADVERSE), "image"]]
    subsets["adverse"] = adverse
    subsets["clear"] = [by_name[n] for n in tags.loc[tags["condition"] == "clear", "image"]]

    yamls = {k: subset_yaml(base, k, v, tmp) for k, v in subsets.items() if v}
    exp_imgs = a.expedition / "images"
    if exp_imgs.is_dir() and any(exp_imgs.iterdir()):
        d = dict(base, path=str(a.expedition.resolve()), test="images")
        yamls["expedition"] = tmp / "expedition.yaml"
        yamls["expedition"].write_text(yaml.safe_dump(d, sort_keys=False))
        subsets["expedition"] = list_images(exp_imgs)

    rows = []
    for pair in a.weights:
        name, w = pair.split("=", 1)
        model = YOLO(w)
        for sub, y in yamls.items():
            m = model.val(
                data=str(y),
                split="test",
                imgsz=a.imgsz,
                device=a.device,
                plots=False,
                verbose=False,
            )
            rows.append(
                {
                    "model": name,
                    "subset": sub,
                    "images": len(subsets[sub]),
                    "condition_tags": tags["method"].iloc[0] if sub != "expedition" else "n/a",
                    "mAP50": round(m.box.map50, 4),
                    "mAP50-95": round(m.box.map, 4),
                    "precision": round(m.box.mp, 4),
                    "recall": round(m.box.mr, 4),
                }
            )
        sample_dir = RESULTS / "samples" / name
        sample_dir.mkdir(parents=True, exist_ok=True)
        picks = (adverse or test_imgs)[: a.samples]
        for p in picks:
            model.predict(str(p), imgsz=a.imgsz, verbose=False)[0].save(
                filename=str(sample_dir / p.name)
            )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
