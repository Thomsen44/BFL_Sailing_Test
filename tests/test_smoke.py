"""End-to-end smoke test: 1-epoch YOLO26n train + val on 8 images, CPU.

Uses Ultralytics' coco8 sample (8 images, auto-downloaded) so CI needs no ship dataset.
It checks that the training/eval stack runs, not that the model is any good.
"""

from pathlib import Path


def test_one_epoch_train_on_8_images(tmp_path: Path):
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(
        data="coco8.yaml",
        epochs=1,
        imgsz=160,
        batch=8,
        device="cpu",
        workers=0,
        seed=0,
        deterministic=True,
        project=str(tmp_path),
        name="smoke",
        plots=False,
        verbose=False,
    )
    best = tmp_path / "smoke" / "weights" / "best.pt"
    assert best.exists()
    m = YOLO(str(best)).val(
        data="coco8.yaml", imgsz=160, device="cpu", workers=0, plots=False, verbose=False
    )
    assert 0.0 <= m.box.map50 <= 1.0
