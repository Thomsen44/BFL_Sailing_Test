"""Gradio demo: upload a maritime image, get ship boxes.

    python app/demo.py                       # uses $MODEL_PATH or runs/augmented|baseline best.pt
On Hugging Face Spaces, put best.pt next to this file and set MODEL_PATH=best.pt.
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    os.environ.get("MODEL_PATH", ""),
    str(ROOT / "runs/augmented/weights/best.pt"),
    str(ROOT / "runs/baseline/weights/best.pt"),
    "yolo26n.pt",  # COCO fallback (class "boat") so the demo still starts without training
]
MODEL_PATH = next(p for p in CANDIDATES if p and (Path(p).exists() or p == "yolo26n.pt"))
model = YOLO(MODEL_PATH)


def detect(image, conf: float):
    if image is None:
        return None, []
    # Gradio gives RGB; Ultralytics treats numpy input as BGR.
    r = model.predict(image[:, :, ::-1], conf=conf, verbose=False)[0]
    rows = [
        [r.names[int(c)], round(float(s), 3), *[round(v) for v in b]]
        for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.tolist(), strict=True)
    ]
    return r.plot()[:, :, ::-1], rows


demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="Image"),
        gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence"),
    ],
    outputs=[
        gr.Image(label="Detections"),
        gr.Dataframe(headers=["class", "conf", "x1", "y1", "x2", "y2"], label="Boxes"),
    ],
    title="maritime-flux-detect",
    description=f"YOLO26 ship detector. Weights: {Path(MODEL_PATH).name}",
)

if __name__ == "__main__":
    demo.launch()
