"""Keep only FLUX edits whose copied labels still fit: every ground-truth box must be
matched by a baseline prediction with IoU >= threshold (one-to-one, greedy by IoU).

This is a proxy for "the ships did not move". It has a known bias: it also drops edits
that are correct but hard for the baseline (e.g. a dark night scene). The drop rate is
reported per condition so that bias is visible rather than hidden.

Usage:
    python -m src.verify_labels --weights runs/baseline/weights/best.pt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from src.common import (
    DATA,
    RESULTS,
    iou_xyxy,
    label_path_for,
    list_images,
    read_yolo_labels,
    xywhn_to_xyxy,
)


def match_all(gt_boxes, pred_boxes, thr: float, gt_cls=None, pred_cls=None) -> tuple[int, float]:
    """Greedy one-to-one matching. Returns (n_matched, min IoU over GT boxes).
    If class lists are given, a match also needs the same class."""
    pairs = []
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(pred_boxes):
            if gt_cls is not None and gt_cls[i] != pred_cls[j]:
                continue
            v = iou_xyxy(g, p)
            if v >= thr:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_g, used_p, best = set(), set(), {}
    for v, i, j in pairs:
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            best[i] = v
    min_iou = min((best.get(i, 0.0) for i in range(len(gt_boxes))), default=1.0)
    return len(used_g), min_iou


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter FLUX edits by label consistency")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=DATA / "synthetic")
    ap.add_argument("--dst", type=Path, default=DATA / "synthetic_verified")
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-class", action="store_true", help="also require the same class")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    images = list_images(a.src / "images" / "train")
    if not images:
        raise SystemExit(f"no images under {a.src}/images/train")
    rows = []
    for img in images:
        gt = read_yolo_labels(label_path_for(img))
        res = model.predict(str(img), conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
        pred = res.boxes.xyxyn.cpu().tolist()
        pcls = res.boxes.cls.int().cpu().tolist()
        g_boxes = [xywhn_to_xyxy(*r[1:]) for r in gt]
        g_cls = [r[0] for r in gt]
        n, min_iou = match_all(
            g_boxes, pred, a.iou, g_cls if a.match_class else None, pcls if a.match_class else None
        )
        keep = len(gt) > 0 and n == len(gt)
        cond = img.stem.rsplit("__", 1)[-1]
        rows.append(
            {
                "image": img.name,
                "condition": cond,
                "gt_boxes": len(gt),
                "pred_boxes": len(pred),
                "matched": n,
                "min_iou": round(min_iou, 4),
                "kept": keep,
            }
        )
        if keep:
            for s, d in [
                (img, a.dst / "images" / "train" / img.name),
                (label_path_for(img), a.dst / "labels" / "train" / f"{img.stem}.txt"),
            ]:
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "label_check.csv", index=False)
    summary = df.groupby("condition")["kept"].agg(total="size", kept="sum")
    summary.loc["ALL"] = [len(df), int(df["kept"].sum())]
    summary["drop_rate"] = (1 - summary["kept"] / summary["total"]).round(4)
    summary.to_csv(RESULTS / "label_check_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
