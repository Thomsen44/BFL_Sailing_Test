"""Fast unit tests: data conversion, splitting, box matching, FLUX client (fake HTTP)."""

from pathlib import Path

import pytest

from src.common import SEASHIPS_CLASSES, iou_xyxy
from src.flux_augment import FluxClient, FluxError, cache_key, process_one, request_with_backoff
from src.prepare_data import block_split, voc_to_yolo
from src.verify_labels import match_all

FIX = Path(__file__).parent / "fixtures"
CFG = {
    "model": "flux-kontext-pro",
    "endpoint": "https://api.example/v1/flux-kontext-pro",
    "seed": 42,
    "aspect_ratio": "16:9",
    "output_format": "jpeg",
    "safety_tolerance": 2,
}


# ---------- data ----------
def test_voc_to_yolo_normalises_and_clips():
    lines = voc_to_yolo(FIX / "000001.xml", SEASHIPS_CLASSES)
    assert len(lines) == 2
    c, x, y, w, h = lines[0].split()
    assert int(c) == SEASHIPS_CLASSES.index("container ship")
    assert float(x) == pytest.approx((100 + 500) / 2 / 1920, abs=1e-5)
    assert float(w) == pytest.approx(400 / 1920, abs=1e-5)
    # second box runs past the right edge (xmax 2000 > 1920) and must be clipped
    c, x, y, w, h = map(float, lines[1].split())
    assert x + w / 2 == pytest.approx(1.0, abs=1e-5)


def test_block_split_is_seeded_disjoint_and_keeps_blocks_together():
    stems = [f"{i:06d}" for i in range(1000)]
    a = block_split(stems, (0.7, 0.15, 0.15), seed=0, block=50)
    b = block_split(stems, (0.7, 0.15, 0.15), seed=0, block=50)
    assert a == b
    assert sorted(sum(a.values(), [])) == stems
    assert [len(a[k]) for k in ("train", "val", "test")] == [700, 150, 150]
    for split, ids in a.items():  # every 50-frame block lies wholly in one split
        blocks = {int(s) // 50 for s in ids}
        for other, oids in a.items():
            if other != split:
                assert not blocks & {int(s) // 50 for s in oids}


# ---------- label check ----------
def test_iou_and_matching():
    assert iou_xyxy((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert iou_xyxy((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    gt = [(0.1, 0.1, 0.3, 0.3), (0.6, 0.6, 0.9, 0.9)]
    preds = [(0.61, 0.6, 0.9, 0.9), (0.1, 0.1, 0.31, 0.3)]
    assert match_all(gt, preds, 0.6)[0] == 2
    # one prediction cannot satisfy two GT boxes
    assert match_all(gt + [(0.1, 0.1, 0.3, 0.3)], preds, 0.6)[0] == 2
    # a shifted box (ship "moved") fails the 0.6 threshold
    assert match_all([(0.1, 0.1, 0.3, 0.3)], [(0.2, 0.1, 0.4, 0.3)], 0.6)[0] == 0
    # class-aware mode
    assert match_all(gt[:1], preds[1:], 0.6, [0], [1])[0] == 0


# ---------- FLUX client with a fake session ----------
class Resp:
    def __init__(self, code=200, body=None, content=b"", headers=None):
        self.status_code, self._body, self.content = code, body, content
        self.headers, self.text = headers or {}, str(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, script):
        self.script, self.calls, self.headers = list(script), [], {}

    def request(self, method, url, **kw):
        self.calls.append((method, url))
        return self.script.pop(0)


def test_backoff_retries_429_and_5xx_then_succeeds():
    s = FakeSession([Resp(429), Resp(503), Resp(200, {"ok": 1})])
    sleeps = []
    r, n = request_with_backoff(s, "GET", "u", sleep=sleeps.append)
    assert r.status_code == 200 and n == 2 and len(sleeps) == 2
    assert sleeps[1] > sleeps[0] * 0.9  # grows (allowing for jitter)


def test_backoff_honours_retry_after_and_gives_up():
    s = FakeSession([Resp(429, headers={"Retry-After": "7"})] * 3)
    sleeps = []
    r, n = request_with_backoff(s, "GET", "u", max_retries=2, sleep=sleeps.append)
    assert r.status_code == 429 and sleeps == [7.0, 7.0]


def test_backoff_does_not_retry_4xx():
    s = FakeSession([Resp(401)])
    r, n = request_with_backoff(s, "GET", "u", sleep=lambda _: None)
    assert r.status_code == 401 and n == 0


def test_client_submit_poll_download():
    s = FakeSession(
        [
            Resp(200, {"id": "abc", "polling_url": "https://poll/abc"}),
            Resp(200, {"status": "Pending"}),
            Resp(503),
            Resp(200, {"status": "Ready", "result": {"sample": "https://cdn/img.jpg"}}),
            Resp(200, content=b"JPEGDATA"),
        ]
    )
    c = FluxClient("k", CFG, session=s, sleep=lambda _: None)
    out, _, _, retries = c.edit(b"img", "add fog")
    assert out == b"JPEGDATA" and retries == 1
    assert s.calls[0] == ("POST", CFG["endpoint"]) and s.calls[1][1] == "https://poll/abc"
    assert s.headers["x-key"] == "k"


def test_client_raises_on_moderation():
    s = FakeSession(
        [Resp(200, {"id": "a", "polling_url": "p"}), Resp(200, {"status": "Content Moderated"})]
    )
    with pytest.raises(FluxError, match="Moderated"):
        FluxClient("k", CFG, session=s, sleep=lambda _: None).edit(b"i", "p")


def test_cache_key_changes_with_prompt_and_seed():
    k = cache_key(b"img", "fog", CFG)
    assert k == cache_key(b"img", "fog", CFG)
    assert k != cache_key(b"img", "night", CFG)
    assert k != cache_key(b"img", "fog", dict(CFG, seed=1))


def _yolo_tree(tmp: Path) -> Path:
    img = tmp / "ds" / "images" / "train" / "000001.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"fake-jpeg")
    lbl = tmp / "ds" / "labels" / "train" / "000001.txt"
    lbl.parent.mkdir(parents=True)
    lbl.write_text("3 0.5 0.5 0.2 0.1\n")
    return img


def test_process_one_calls_api_once_then_hits_cache(tmp_path):
    img = _yolo_tree(tmp_path)

    class Client:
        n = 0

        def edit(self, data, prompt):
            Client.n += 1
            return b"EDITED", 0.1, 2.0, 0

    args = ("fog", "add fog", CFG, Client(), tmp_path / "cache", tmp_path / "syn", False)
    _, r1 = process_one(img, *args)
    _, r2 = process_one(img, *args)
    assert (r1.status, r2.status, Client.n) == ("ok", "cached", 1)
    out = tmp_path / "syn" / "images" / "train" / "000001__fog.jpg"
    assert out.read_bytes() == b"EDITED"
    assert (tmp_path / "syn" / "labels" / "train" / "000001__fog.txt").read_text() == (
        "3 0.5 0.5 0.2 0.1\n"
    )


def test_dry_run_makes_no_calls(tmp_path):
    img = _yolo_tree(tmp_path)
    _, r = process_one(img, "fog", "p", CFG, None, tmp_path / "c", tmp_path / "s", True)
    assert r.status == "dry_run" and not (tmp_path / "s").exists()
