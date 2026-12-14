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


class _Stop(Exception):
    pass


def test_resume_only_unfinished_runs(tmp_path: Path):
    """An interrupted run is 'unfinished' and resumes to completion; a completed run is
    'finished' (resuming it would silently start a fresh default run, see train.py)."""
    from ultralytics import YOLO

    from src.train import checkpoint_state

    def stop_after_first_epoch(trainer):
        if trainer.epoch == 0:
            raise _Stop

    model = YOLO("yolo26n.pt")
    model.add_callback("on_model_save", stop_after_first_epoch)
    try:
        model.train(
            data="coco8.yaml",
            epochs=2,
            imgsz=160,
            batch=8,
            device="cpu",
            workers=0,
            project=str(tmp_path),
            name="r",
            plots=False,
            verbose=False,
        )
    except _Stop:
        pass
    last = tmp_path / "r" / "weights" / "last.pt"
    assert checkpoint_state(last) == "unfinished"
    YOLO(str(last)).train(resume=True)
    assert checkpoint_state(last) == "finished"
    assert checkpoint_state(tmp_path / "nope.pt") == "missing"
