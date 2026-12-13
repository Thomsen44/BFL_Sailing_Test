"""Download SeaShips, convert Pascal VOC boxes to YOLO, write seeded train/val/test splits.

SeaShips frames are consecutive video frames, so a random per-image split leaks
near-duplicate frames from train into test. We split by blocks of consecutive
frame ids (``--block``) instead, which keeps neighbouring frames in the same split.

Usage:
    python -m src.prepare_data --raw data/raw/SeaShips            # already extracted
    python -m src.prepare_data --url <zip url> --raw data/raw      # download first
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

from src.common import CONFIGS, DATA, RESULTS, SEASHIPS_CLASSES, list_images

SPLITS = ("train", "val", "test")


def download(url: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zpath = dest_dir / Path(url.split("?")[0]).name
    if not zpath.exists():
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest_dir)
    return dest_dir


def find_voc_root(raw: Path) -> Path:
    """Return the folder holding JPEGImages/ and Annotations/ (searches one level deep)."""
    for cand in [raw, *[p for p in raw.rglob("*") if p.is_dir()]]:
        if (cand / "JPEGImages").is_dir() and (cand / "Annotations").is_dir():
            return cand
    raise FileNotFoundError(f"No JPEGImages/ + Annotations/ under {raw}")


def voc_to_yolo(xml_path: Path, classes: list[str]) -> list[str]:
    """Convert one VOC annotation to YOLO lines 'cls xc yc w h' (normalised)."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.find("width").text)
    h = float(size.find("height").text)
    lines = []
    for obj in root.iter("object"):
        name = obj.find("name").text.strip().lower().replace("_", " ")
        if name not in classes:
            raise ValueError(f"{xml_path.name}: unknown class {name!r}")
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, x1), min(w, x2)
        y1, y2 = max(0.0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"{classes.index(name)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        )
    return lines


def block_split(
    stems: list[str], ratios: tuple[float, float, float], seed: int, block: int
) -> dict[str, list[str]]:
    """Group sorted stems into consecutive blocks, shuffle blocks with `seed`, assign by ratio."""
    stems = sorted(stems)
    blocks = [stems[i : i + block] for i in range(0, len(stems), block)]
    random.Random(seed).shuffle(blocks)
    n = len(stems)
    targets = [round(n * ratios[0]), round(n * (ratios[0] + ratios[1]))]
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    count = 0
    for b in blocks:
        split = "train" if count < targets[0] else "val" if count < targets[1] else "test"
        out[split].extend(b)
        count += len(b)
    return {k: sorted(v) for k, v in out.items()}


def build(raw: Path, out: Path, ratios, seed: int, block: int) -> dict[str, int]:
    voc = find_voc_root(raw)
    images = {p.stem: p for p in list_images(voc / "JPEGImages")}
    stems = [s for s in images if (voc / "Annotations" / f"{s}.xml").exists()]
    splits = block_split(stems, ratios, seed, block)
    for split, ids in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for s in ids:
            src = images[s]
            shutil.copy2(src, out / "images" / split / src.name)
            lines = voc_to_yolo(voc / "Annotations" / f"{s}.xml", SEASHIPS_CLASSES)
            (out / "labels" / split / f"{s}.txt").write_text("\n".join(lines) + "\n")
    return {k: len(v) for k, v in splits.items()}


def write_data_yaml(out: Path, path: Path) -> None:
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(SEASHIPS_CLASSES))
    path.write_text(
        f"# written by src/prepare_data.py\npath: {out.resolve()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=DATA / "raw")
    ap.add_argument("--url", help="zip URL to download into --raw first")
    ap.add_argument("--out", type=Path, default=DATA / "seaships")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=50, help="consecutive frames per split block")
    a = ap.parse_args()

    if a.url:
        download(a.url, a.raw)
    sizes = build(a.raw, a.out, tuple(a.ratios), a.seed, a.block)
    write_data_yaml(a.out, CONFIGS / "data.yaml")
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "split_sizes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "images", "seed", "block"])
        for k in SPLITS:
            w.writerow([k, sizes[k], a.seed, a.block])
    print("split sizes:", sizes, "-> configs/data.yaml, results/split_sizes.csv")


if __name__ == "__main__":
    main()
