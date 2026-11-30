"""SAM endpoints with a fake Ultralytics predictor (fast, no model needed).

The fake behaves like Ultralytics' predictor: `set_image` "encodes" (counted),
`setup_source` + `features` restore a cached image, and calling it returns
masks + scores. This tests our caching, validation and conversion logic.
"""


import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.sam import SamService, get_sam_service
from tests import images_factory as f


class FakePredictor:
    """Only the encoder side: `set_image` "encodes" (counted), `setup_source` restores."""

    def __init__(self) -> None:
        self.encodes = 0
        self.features = None
        self.shape = None

    def set_image(self, img: np.ndarray) -> None:
        self.encodes += 1
        self.shape = img.shape[:2]
        self.features = ("features", self.encodes)

    def setup_source(self, img: np.ndarray) -> None:
        self.shape = img.shape[:2]


def fake_decoder(svc: SamService):
    """Stand-in for SamService._decode: square masks around the first click
    (3 sizes when multimask) or the box, as 256x256 low-res logits of the
    1024 px letterboxed input, like the real decoder."""
    calls: list[dict] = []

    def decode(img_h, img_w, pts, labels, box, mask_input, multimask):
        calls.append({"pts": pts, "labels": labels, "box": box, "mask_input": mask_input, "multimask": multimask})
        g = 1024 / max(img_h, img_w) / 4  # image px -> low-res grid

        def logits(x1, y1, x2, y2):
            m = np.full((256, 256), -10.0, np.float32)
            m[round(y1 * g):round(y2 * g), round(x1 * g):round(x2 * g)] = 10.0
            return m

        if box:
            masks = [logits(*box)]
        else:
            x, y = pts[0]
            masks = [logits(x - r, y - r, x + r, y + r) for r in ((2, 4, 6) if multimask else (4,))]
        scores = np.array([0.5, 0.9, 0.7][: len(masks)] if len(masks) > 1 else [0.95], np.float32)
        return np.stack(masks), scores

    svc._decode = decode
    return calls


@pytest.fixture()
def sam() -> SamService:
    svc = SamService("fake.pt", cache_size=2)
    svc._predictor = FakePredictor()
    svc.calls = fake_decoder(svc)
    svc.status, svc.device = "ready", "cpu"
    svc._ready.set()
    app.dependency_overrides[get_sam_service] = lambda: svc
    yield svc
    app.dependency_overrides.pop(get_sam_service, None)


def make_images(client: TestClient, n: int = 1) -> list[int]:
    pid = client.post("/api/projects", json={"name": "sam"}).json()["id"]
    files = [("files", (f"{i}.png", f.png(40 + i, 30))) for i in range(n)]
    return [r["image_id"] for r in client.post(f"/api/projects/{pid}/images", files=files).json()["results"]]


def test_status(client: TestClient, sam: SamService) -> None:
    body = client.get("/api/ai/status").json()
    assert body["sam"] == {"model": "fake.pt", "device": "cpu", "status": "ready", "error": None, "examples": False}
    assert body["detector"]["status"] in {"not_loaded", "loading", "ready", "error"}


def test_prepare_encodes_once(client: TestClient, sam: SamService) -> None:
    (iid,) = make_images(client)
    first = client.post(f"/api/images/{iid}/sam/prepare").json()
    second = client.post(f"/api/images/{iid}/sam/prepare").json()
    assert first["cached"] is False and first["embed_ms"] is not None
    assert second == {"cached": True, "embed_ms": None}
    assert sam._predictor.encodes == 1


def test_single_click_uses_multimask_and_best_score(client: TestClient, sam: SamService) -> None:
    (iid,) = make_images(client)
    r = client.post(f"/api/images/{iid}/sam/predict", json={"points": [[20, 15]], "labels": [1]}).json()
    assert r["found"] and r["score"] == pytest.approx(0.9)
    assert r["bbox"] == [16, 11, 8, 8]  # the r=4 candidate (score 0.9), not r=2 or r=6
    assert sam.calls[-1]["multimask"] is True


def test_more_prompts_use_single_mask(client: TestClient, sam: SamService) -> None:
    (iid,) = make_images(client)
    client.post(f"/api/images/{iid}/sam/predict", json={"points": [[20, 15], [5, 5]], "labels": [1, 0]})
    assert sam.calls[-1]["multimask"] is False
    assert sam.calls[-1]["labels"] == [1, 0]


def test_previous_mask_is_fed_back_and_clicks_capped(client: TestClient, sam: SamService) -> None:
    """Click 2 gets click 1's low-res logits as mask_input; with feedback only the
    last 8 clicks are sent; undoing a click reuses the cached state."""
    (iid,) = make_images(client)
    url = f"/api/images/{iid}/sam/predict"
    client.post(url, json={"points": [[20, 15]], "labels": [1]})
    assert sam.calls[-1]["mask_input"] is None
    first = sam._logits[next(reversed(sam._logits))]
    client.post(url, json={"points": [[20, 15], [21, 16]], "labels": [1, 1]})
    assert sam.calls[-1]["mask_input"] is first
    pts = [[20, 15]] + [[20 + k % 3, 15] for k in range(11)]
    for n in range(2, len(pts) + 1):
        client.post(url, json={"points": pts[:n], "labels": [1] * n})
    assert len(sam.calls[-1]["pts"]) == 8 and sam.calls[-1]["mask_input"] is not None


def test_plain_mode_sends_everything_without_memory(client: TestClient, sam: SamService) -> None:
    sam.refine = False
    (iid,) = make_images(client)
    pts = [[20, 15]] * 10
    client.post(f"/api/images/{iid}/sam/predict", json={"points": pts, "labels": [1] * 10})
    assert len(sam.calls[-1]["pts"]) == 10 and sam.calls[-1]["mask_input"] is None


def test_box_prompt_clamped_and_converted(client: TestClient, sam: SamService) -> None:
    (iid,) = make_images(client)  # 40 x 30
    r = client.post(f"/api/images/{iid}/sam/predict", json={"box": [30, 25, 10, 5]}).json()  # reversed corners
    assert r["bbox"] == [10, 5, 20, 20]
    r = client.post(f"/api/images/{iid}/sam/predict", json={"box": [-10, -10, 100, 100]}).json()
    assert r["bbox"] == [0, 0, 40, 30]  # clamped to the image


def test_cache_reused_across_images_and_evicts(client: TestClient, sam: SamService) -> None:
    a, b, c = make_images(client, 3)
    for iid in (a, b, a, b):  # switching back and forth: encoded once each
        client.post(f"/api/images/{iid}/sam/predict", json={"points": [[10, 10]], "labels": [1]})
    assert sam._predictor.encodes == 2
    client.post(f"/api/images/{c}/sam/prepare")  # cache size 2 -> evicts a (least recently used)
    client.post(f"/api/images/{a}/sam/prepare")
    assert sam._predictor.encodes == 4


@pytest.mark.parametrize(
    ("body", "msg"),
    [
        ({"points": [[1, 1]], "labels": [0]}, "positive click or a box"),
        ({"points": [[1, 1]], "labels": []}, "needs a label"),
        ({"points": [[1, 1]], "labels": [2]}, "must be 1"),
        ({"box": [5, 5, 5.5, 20]}, "too small"),
        ({}, "positive click or a box"),
    ],
)
def test_invalid_prompts(client: TestClient, sam: SamService, body: dict, msg: str) -> None:
    (iid,) = make_images(client)
    res = client.post(f"/api/images/{iid}/sam/predict", json=body)
    assert res.status_code == 422 and msg in res.json()["detail"]


def test_not_ready_gives_503(client: TestClient) -> None:
    svc = SamService("x.pt", 2)
    svc.status, svc.error = "error", "weights missing"
    svc._ready.set()
    app.dependency_overrides[get_sam_service] = lambda: svc
    try:
        (iid,) = make_images(client)
        res = client.post(f"/api/images/{iid}/sam/predict", json={"points": [[1, 1]], "labels": [1]})
        assert res.status_code == 503 and "weights missing" in res.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_sam_service, None)
