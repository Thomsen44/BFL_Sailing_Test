"""Singapore Maritime Dataset (SMD) -> YOLO.

SMD ships as videos (*.avi) plus one MATLAB ground-truth file per video
(<video stem>_ObjectGT.mat). Each GT file holds `structXML`, a 1 x F struct array with one
entry per frame; entry f has `Object` (n x 1 type codes) and `BB` (n x 4 boxes:
top-left x, y, width, height in pixels). Type codes, from the dataset's
"Explanation of GT files.pdf": 1 Ferry, 2 Buoy, 3 Vessel/ship, 4 Speed boat, 5 Boat,
6 Kayak, 7 Sail boat, 8 Swimming person, 9 Flying bird/plane, 10 Other.

Splits are made per video (never per frame), stratified by condition, so near-identical
neighbouring frames can never sit on both sides of the train/test line.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SMD_TYPES = {1: "ferry", 2: "buoy", 3: "vessel/ship", 4: "speed boat", 5: "boat",
             6: "kayak", 7: "sail boat", 8: "swimming person", 9: "flying bird/plane",
             10: "other"}  # fmt: skip

# Class schemes: SMD type code -> YOLO class id. Codes not listed are dropped.
SCHEMES: dict[str, tuple[list[str], dict[int, int]]] = {
    # one class for every watercraft; the default, since SMD types are very imbalanced
    "vessel": (["vessel"], {1: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}),
    "types": (
        ["ferry", "vessel/ship", "speed boat", "boat", "kayak", "sail boat"],
        {1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5},
    ),
}

GT_SUFFIX = "_ObjectGT.mat"


@dataclass
class Video:
    stem: str
    video: Path
    gt: Path
    source: str  # VIS_Onshore | VIS_Onboard | NIR
    condition: str  # haze | rain | nir | clear


def condition_of(stem: str, source: str) -> str:
    """Condition from the recording's name, as the dataset authors labelled it."""
    s = stem.lower()
    if "haze" in s:
        return "haze"
    if "rain" in s:
        return "rain"
    if source.upper() == "NIR":
        return "nir"
    return "clear"


def source_of(path: Path) -> str:
    for part in path.parts:
        if re.fullmatch(r"(VIS_Onshore|VIS_Onboard|NIR)", part, flags=re.I):
            return part
    return "unknown"


def find_videos(raw: Path, sources: list[str]) -> tuple[list[Video], list[str]]:
    """Pair every video with its GT file. Returns (pairs, problems)."""
    gts = {p.name[: -len(GT_SUFFIX)]: p for p in raw.rglob(f"*{GT_SUFFIX}")}
    vids = {p.stem: p for p in raw.rglob("*") if p.suffix.lower() in {".avi", ".mp4"}}
    wanted = {s.lower() for s in sources}
    pairs, problems = [], []
    for stem in sorted(set(gts) | set(vids)):
        src = source_of(vids.get(stem) or gts[stem])
        if src.lower() not in wanted:
            continue
        if stem not in vids:
            problems.append(f"{stem}: GT file but no video")
            continue
        if stem not in gts:
            problems.append(f"{stem}: video but no GT file")
            continue
        pairs.append(Video(stem, vids[stem], gts[stem], src, condition_of(stem, src)))
    return pairs, problems


def load_gt(path: Path) -> list[list[tuple[int, float, float, float, float]]]:
    """Per frame: list of (type_code, x, y, w, h) in pixels."""
    from scipy.io import loadmat

    s = loadmat(str(path))["structXML"]
    frames = []
    for f in range(s.shape[1]):
        e = s[0, f]
        codes = np.asarray(e["Object"]).ravel()
        bbs = np.asarray(e["BB"], dtype=float).reshape(-1, 4)
        if len(codes) != len(bbs):
            raise ValueError(f"{path.name} frame {f}: {len(codes)} types vs {len(bbs)} boxes")
        frames.append([(int(c), *map(float, b)) for c, b in zip(codes, bbs, strict=True)])
    return frames


def to_yolo(objs, width: int, height: int, cmap: dict[int, int], min_px: float = 2.0) -> list[str]:
    """Clip boxes to the image, drop unmapped types and slivers, return YOLO lines."""
    lines = []
    for code, x, y, w, h in objs:
        if code not in cmap:
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w), min(float(height), y + h)
        if x2 - x1 < min_px or y2 - y1 < min_px:
            continue
        lines.append(
            f"{cmap[code]} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def split_videos(videos: list[Video], ratios, seed: int, sizes: dict[str, int]) -> dict[str, str]:
    """Assign whole videos to splits, stratified by condition.

    Within each condition, videos are shuffled with `seed` and each goes to the split that
    is furthest below its frame target. Ties favour train, then test, then val, so the
    first video of every condition trains, and a condition with three or more videos
    has at least one video in every split.
    """
    order = ("train", "test", "val")
    share = dict(zip(("train", "val", "test"), ratios, strict=True))
    out: dict[str, str] = {}
    by_cond: dict[str, list[Video]] = {}
    for v in videos:
        by_cond.setdefault(v.condition, []).append(v)
    for cond in sorted(by_cond):
        group = sorted(by_cond[cond], key=lambda v: v.stem)
        random.Random(f"{seed}-{cond}").shuffle(group)
        total = sum(sizes[v.stem] for v in group) or 1
        got = dict.fromkeys(order, 0)
        for v in group:
            split = min(order, key=lambda s: got[s] / (share[s] * total) if share[s] else 9e9)
            out[v.stem] = split
            got[split] += sizes[v.stem]
    return out


def extract_frames(
    video: Video, frame_dir: Path, label_dir: Path, every: int, cmap: dict[int, int]
) -> dict:
    """Write every `every`-th frame that has GT as jpg + YOLO txt. Returns stats."""
    import cv2

    gt = load_gt(video.gt)
    cap = cv2.VideoCapture(str(video.video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video.video}")
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    written = boxes = 0
    f = 0
    while f < len(gt):
        ok, img = cap.read()
        if not ok:
            break
        if f % every == 0:
            h, w = img.shape[:2]
            lines = to_yolo(gt[f], w, h, cmap)
            name = f"{video.stem}_f{f:05d}"
            cv2.imwrite(str(frame_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (label_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            written += 1
            boxes += len(lines)
        f += 1
    cap.release()
    return {
        "video": video.stem,
        "source": video.source,
        "condition": video.condition,
        "video_frames": n_video,
        "gt_frames": len(gt),
        "frames_read": f,
        "frames_written": written,
        "boxes": boxes,
    }
