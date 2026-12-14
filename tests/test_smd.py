"""SMD conversion tests on generated videos + .mat files that mimic the real layout:
structXML is a 1 x F struct array; each frame has Object (n x 1) and BB (n x 4, x y w h)."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from src import smd


def write_gt(path: Path, frames: list[list[tuple[int, float, float, float, float]]]) -> None:
    dt = [("Object", "O"), ("BB", "O")]
    arr = np.zeros((1, len(frames)), dtype=dt)
    for i, objs in enumerate(frames):
        arr[0, i]["Object"] = np.array([[o[0]] for o in objs], dtype=np.uint8).reshape(-1, 1)
        arr[0, i]["BB"] = np.array([o[1:] for o in objs], dtype=float).reshape(-1, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(path), {"structXML": arr})


def write_video(path: Path, n: int, w: int = 320, h: int = 180) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), (i * 7) % 255, np.uint8))
    vw.release()


def make_smd(root: Path, n_frames: int = 20) -> Path:
    objs = [(3, -5.0, 40.0, 100.0, 30.0), (8, 10, 10, 5, 5), (5, 300.0, 150.0, 50.0, 50.0)]
    for stem in [
        "MVI_0001_VIS",
        "MVI_0002_VIS",
        "MVI_0003_VIS",
        "MVI_0004_VIS",
        "MVI_0005_VIS_Haze",
        "MVI_0006_VIS_Haze",
        "MVI_0007_VIS_Haze",
    ]:
        write_video(root / "VIS_Onshore" / "Videos" / f"{stem}.avi", n_frames)
        write_gt(root / "VIS_Onshore" / "ObjectGT" / f"{stem}_ObjectGT.mat", [objs] * n_frames)
    # an onboard GT whose video is missing (the real upload had this) and a NIR pair
    write_gt(root / "VIS_Onboard" / "ObjectGT" / "MVI_0801_VIS_OB_ObjectGT.mat", [objs])
    write_video(root / "NIR" / "Videos" / "MVI_0900_NIR.avi", 5)
    write_gt(root / "NIR" / "ObjectGT" / "MVI_0900_NIR_ObjectGT.mat", [objs] * 5)
    return root


def test_load_gt_and_to_yolo_clip_and_filter(tmp_path):
    p = tmp_path / "x_ObjectGT.mat"
    write_gt(p, [[(3, -5.0, 40.0, 100.0, 30.0), (8, 10, 10, 5, 5), (5, 300, 150, 50, 50)], []])
    gt = smd.load_gt(p)
    assert len(gt) == 2 and gt[1] == [] and gt[0][0] == (3, -5.0, 40.0, 100.0, 30.0)
    names, cmap = smd.SCHEMES["vessel"]
    lines = smd.to_yolo(gt[0], 320, 180, cmap)
    assert len(lines) == 2  # swimming person (8) dropped
    c, x, y, w, h = map(float, lines[0].split())
    assert c == 0 and x - w / 2 == pytest.approx(0.0, abs=1e-6)  # clipped at the left edge
    assert w == pytest.approx(95 / 320, abs=1e-6)
    c, x, y, w, h = map(float, lines[1].split())
    assert (x + w / 2, y + h / 2) == (pytest.approx(1.0), pytest.approx(1.0))  # clipped
    _, tmap = smd.SCHEMES["types"]
    assert [ln.split()[0] for ln in smd.to_yolo(gt[0], 320, 180, tmap)] == ["1", "3"]


def test_conditions_from_names():
    assert smd.condition_of("MVI_1448_VIS_Haze", "VIS_Onshore") == "haze"
    assert smd.condition_of("MVI_0801_VIS_OB", "VIS_Onboard") == "clear"
    assert smd.condition_of("MVI_0900_NIR", "NIR") == "nir"


def test_split_is_per_video_seeded_and_stratified():
    vids = [smd.Video(f"v{i}", Path(), Path(), "VIS_Onshore", "clear") for i in range(20)]
    vids += [smd.Video(f"h{i}", Path(), Path(), "VIS_Onshore", "haze") for i in range(3)]
    sizes = {v.stem: 100 for v in vids}
    a = smd.split_videos(vids, (0.7, 0.15, 0.15), 0, sizes)
    assert a == smd.split_videos(vids, (0.7, 0.15, 0.15), 0, sizes)
    assert sorted(a[f"h{i}"] for i in range(3)) == ["test", "train", "val"]
    clear = pd.Series([a[f"v{i}"] for i in range(20)]).value_counts()
    assert clear["train"] == 14 and clear["val"] == 3 and clear["test"] == 3


def test_build_smd_end_to_end(tmp_path, monkeypatch):
    from src import prepare_data

    raw = make_smd(tmp_path / "raw")
    out = tmp_path / "out"
    df, problems = prepare_data.build_smd(
        raw, out, (0.7, 0.15, 0.15), 0, 5, ["VIS_Onshore", "VIS_Onboard"], "vessel"
    )
    assert "MVI_0801_VIS_OB: GT file but no video" in problems
    assert set(df["video"]) == {f"MVI_000{i}_VIS" for i in range(1, 5)} | {
        f"MVI_000{i}_VIS_Haze" for i in range(5, 8)
    }  # NIR excluded by default
    assert (df["frames_written"] == 4).all()  # 20 frames, every 5th
    for _, r in df.iterrows():  # each video lands wholly in one split
        imgs = list((out / "images").glob(f"*/{r.video}_f*.jpg"))
        assert {p.parent.name for p in imgs} == {r.split} and len(imgs) == 4
        lbl = out / "labels" / r.split / f"{r.video}_f00000.txt"
        assert len(lbl.read_text().splitlines()) == 2
    assert set(df.loc[df.condition == "haze", "split"]) == {"train", "val", "test"}


def test_too_few_videos_fails_loudly(tmp_path):
    """The first real Colab run: 5 onboard videos uploaded, but only 2 have object GT
    (the other 3 ship with horizon GT only). That used to leave train empty and crash
    later in training; now it stops at data prep and says why."""
    from src import prepare_data

    raw = tmp_path / "raw" / "VIS_Onboard"
    objs = [(3, 10.0, 10.0, 50.0, 20.0)]
    for stem in ["MVI_0790_VIS_OB", "MVI_0801_VIS_OB"]:
        write_video(raw / "Videos" / f"{stem}.avi", 10)
        write_gt(raw / "ObjectGT" / f"{stem}_ObjectGT.mat", [objs] * 10)
    for stem in ["MVI_0789_VIS_OB", "MVI_0795_VIS_OB", "MVI_0804_VIS_OB"]:
        write_video(raw / "Videos" / f"{stem}.avi", 10)
    with pytest.raises(SystemExit, match="Need at least one video per split") as e:
        prepare_data.build_smd(
            tmp_path / "raw", tmp_path / "out", (0.7, 0.15, 0.15), 0, 5, ["VIS_Onboard"], "vessel"
        )
    assert "MVI_0789_VIS_OB: video but no GT file" in str(e.value)
    assert not (tmp_path / "out").exists()  # nothing half-written


def test_three_videos_fill_train_first():
    vids = [smd.Video(f"v{i}", Path(), Path(), "VIS_Onboard", "clear") for i in range(3)]
    a = smd.split_videos(vids, (0.7, 0.15, 0.15), 0, {v.stem: 100 for v in vids})
    assert sorted(a.values()) == ["test", "train", "val"]
    two = smd.split_videos(vids[:2], (0.7, 0.15, 0.15), 0, {v.stem: 100 for v in vids})
    assert "train" in two.values()
