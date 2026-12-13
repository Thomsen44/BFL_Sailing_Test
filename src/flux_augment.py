"""Generate fog / night / rough-sea variants of training images with FLUX.1 Kontext [pro].

Flow per (image, condition):
  cache hit?  -> reuse, log status=cached, cost 0
  submit      -> POST endpoint with base64 image + prompt, returns id + polling_url
  poll        -> GET polling_url until status == Ready (or a terminal failure)
  download    -> fetch result.sample right away (signed URLs expire after ~10 min)
  label copy  -> the source YOLO label file is copied next to the edit unchanged

Every HTTP call retries 429 / 5xx / connection errors with exponential backoff + jitter.
The cache key is sha256(image bytes, prompt, model, seed, aspect, format), so a rerun with
the same inputs makes no API calls and costs nothing.

Usage:
    python -m src.flux_augment --dry-run --limit 300
    python -m src.flux_augment --limit 300 --conditions fog night rough_sea
    python -m src.flux_augment --single some_boat.jpg --conditions fog   # step-1 manual check
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

from src.common import CONFIGS, DATA, RESULTS, label_path_for, list_images, load_yaml, sha256_bytes

RETRY_STATUS = {429, 500, 502, 503, 504}
FAIL_STATUSES = {"Error", "Failed", "Request Moderated", "Content Moderated", "Task not found"}
LOG_FIELDS = [
    "timestamp", "image", "condition", "cache_key", "status", "detail",
    "submit_s", "generate_s", "total_s", "retries", "cached", "usd_estimate",
]  # fmt: skip


class FluxError(RuntimeError):
    pass


@dataclass
class EditResult:
    status: str  # ok | cached | failed | dry_run
    path: Path | None
    detail: str = ""
    submit_s: float = 0.0
    generate_s: float = 0.0
    retries: int = 0


def request_with_backoff(
    session: requests.Session,
    method: str,
    url: str,
    *,
    max_retries: int = 6,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep=time.sleep,
    **kw,
) -> tuple[requests.Response, int]:
    """Send a request, retrying 429/5xx/connection errors. Returns (response, retries_used)."""
    for attempt in range(max_retries + 1):
        try:
            resp = session.request(method, url, timeout=60, **kw)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == max_retries:
                raise
        else:
            if resp.status_code not in RETRY_STATUS:
                return resp, attempt
            if attempt == max_retries:
                return resp, attempt
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                sleep(min(float(retry_after), max_delay))
                continue
        sleep(min(max_delay, base_delay * 2**attempt) * (0.5 + random.random() / 2))
    raise AssertionError("unreachable")


class FluxClient:
    def __init__(
        self,
        api_key: str,
        cfg: dict,
        session: requests.Session | None = None,
        poll_interval: float = 1.5,
        poll_timeout: float = 300.0,
        sleep=time.sleep,
    ):
        self.cfg = cfg
        self.s = session or requests.Session()
        self.s.headers.update({"x-key": api_key, "accept": "application/json"})
        self.poll_interval, self.poll_timeout, self.sleep = poll_interval, poll_timeout, sleep

    def edit(self, image_bytes: bytes, prompt: str) -> tuple[bytes, float, float, int]:
        """Return (jpeg bytes, submit seconds, generate seconds, retries)."""
        payload = {
            "prompt": prompt,
            "input_image": base64.b64encode(image_bytes).decode(),
            "seed": self.cfg["seed"],
            "aspect_ratio": self.cfg["aspect_ratio"],
            "output_format": self.cfg["output_format"],
            "safety_tolerance": self.cfg["safety_tolerance"],
        }
        t0 = time.monotonic()
        r, retries = request_with_backoff(
            self.s, "POST", self.cfg["endpoint"], json=payload, sleep=self.sleep
        )
        if r.status_code != 200:
            raise FluxError(f"submit HTTP {r.status_code}: {r.text[:200]}")
        job = r.json()
        polling_url = job.get("polling_url")
        if not polling_url:
            raise FluxError(f"no polling_url in submit response: {job}")
        t1 = time.monotonic()
        while True:
            if time.monotonic() - t1 > self.poll_timeout:
                raise FluxError(f"poll timeout after {self.poll_timeout}s (id={job.get('id')})")
            self.sleep(self.poll_interval)
            pr, n = request_with_backoff(self.s, "GET", polling_url, sleep=self.sleep)
            retries += n
            if pr.status_code != 200:
                raise FluxError(f"poll HTTP {pr.status_code}: {pr.text[:200]}")
            body = pr.json()
            status = body.get("status")
            if status == "Ready":
                sample_url = body["result"]["sample"]
                break
            if status in FAIL_STATUSES:
                raise FluxError(f"status={status}: {json.dumps(body)[:200]}")
        dr, n = request_with_backoff(self.s, "GET", sample_url, sleep=self.sleep)
        retries += n
        if dr.status_code != 200:
            raise FluxError(f"download HTTP {dr.status_code}")
        t2 = time.monotonic()
        return dr.content, t1 - t0, t2 - t1, retries


def cache_key(image_bytes: bytes, prompt: str, cfg: dict) -> str:
    meta = json.dumps(
        {k: cfg[k] for k in ("model", "seed", "aspect_ratio", "output_format")}, sort_keys=True
    )
    return sha256_bytes(image_bytes, prompt.encode(), meta.encode())


def process_one(
    image: Path,
    condition: str,
    prompt: str,
    cfg: dict,
    client: FluxClient | None,
    cache_dir: Path,
    out_dir: Path,
    dry_run: bool,
) -> tuple[str, EditResult]:
    data = image.read_bytes()
    key = cache_key(data, prompt, cfg)
    cached = cache_dir / f"{key}.jpg"
    dest_img = out_dir / "images" / "train" / f"{image.stem}__{condition}.jpg"
    if cached.exists():
        res = EditResult("cached", dest_img)
    elif dry_run:
        return key, EditResult("dry_run", None, "would call API")
    else:
        try:
            out, ts, tg, nr = client.edit(data, prompt)
        except (FluxError, requests.RequestException) as e:
            return key, EditResult("failed", None, str(e)[:300])
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_bytes(out)
        tmp.replace(cached)  # atomic: a crash never leaves a half-written cache entry
        res = EditResult("ok", dest_img, submit_s=ts, generate_s=tg, retries=nr)
    dest_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, dest_img)
    src_lbl = source_label(image)
    if src_lbl is not None:  # --single on a loose image has no label to copy
        dest_lbl = label_path_for(dest_img)
        dest_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_lbl, dest_lbl)
    return key, res


def source_label(image: Path) -> Path | None:
    try:
        p = label_path_for(image)
    except ValueError:
        return None
    return p if p.exists() else None


def select_images(train_dir: Path, limit: int, seed: int) -> list[Path]:
    imgs = [p for p in list_images(train_dir) if label_path_for(p).exists()]
    random.Random(seed).shuffle(imgs)
    return sorted(imgs[:limit])


def main() -> None:
    ap = argparse.ArgumentParser(description="FLUX Kontext adverse-weather augmentation")
    ap.add_argument("--train-dir", type=Path, default=DATA / "seaships" / "images" / "train")
    ap.add_argument("--single", type=Path, help="edit one image (step-1 prompt check)")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="seed for picking which images to edit")
    ap.add_argument("--out", type=Path, default=DATA / "synthetic")
    ap.add_argument("--cache", type=Path, default=DATA / "flux_cache")
    ap.add_argument("--log", type=Path, default=RESULTS / "flux_log.csv")
    a = ap.parse_args()

    cfg = load_yaml(CONFIGS / "flux_prompts.yaml")
    conditions = a.conditions or list(cfg["conditions"])
    unknown = set(conditions) - set(cfg["conditions"])
    if unknown:
        ap.error(f"unknown conditions {unknown}; known: {list(cfg['conditions'])}")

    if a.single:
        images = [a.single]
        a.out = a.out.parent / "kontext_check"
    else:
        images = select_images(a.train_dir, a.limit, a.seed)
    jobs = [(img, c) for img in images for c in conditions]

    client = None
    if not a.dry_run:
        key = os.environ.get("BFL_API_KEY")
        if not key:
            raise SystemExit("BFL_API_KEY is not set. Use --dry-run, or export the key.")
        client = FluxClient(key, cfg)

    price = cfg.get("usd_per_image")
    a.log.parent.mkdir(parents=True, exist_ok=True)
    new_file = not a.log.exists()
    counts: dict[str, int] = {}
    with open(a.log, "a", newline="") as f, ThreadPoolExecutor(a.workers) as pool:
        w = csv.DictWriter(f, LOG_FIELDS)
        if new_file:
            w.writeheader()
        futs = {
            pool.submit(
                process_one, img, c, cfg["conditions"][c], cfg, client, a.cache, a.out, a.dry_run
            ): (img, c)
            for img, c in jobs
        }
        for fut in as_completed(futs):
            img, c = futs[fut]
            key, r = fut.result()
            counts[r.status] = counts.get(r.status, 0) + 1
            w.writerow(
                {
                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                    "image": img.name,
                    "condition": c,
                    "cache_key": key[:16],
                    "status": r.status,
                    "detail": r.detail,
                    "submit_s": f"{r.submit_s:.2f}",
                    "generate_s": f"{r.generate_s:.2f}",
                    "total_s": f"{r.submit_s + r.generate_s:.2f}",
                    "retries": r.retries,
                    "cached": r.status == "cached",
                    "usd_estimate": (price if r.status == "ok" and price is not None else 0),
                }
            )
            f.flush()
    paid = counts.get("ok", 0)
    cost = f"${paid * price:.2f} at ${price}/image" if price is not None else "price not set"
    print(f"{len(jobs)} jobs: {counts}; billed edits: {paid} ({cost}); log: {a.log}")


if __name__ == "__main__":
    main()
