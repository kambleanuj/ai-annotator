"""The REAL SAM model on synthetic shapes with exact ground truth.

Runs in Docker (weights are baked into the image); skipped elsewhere.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import get_settings
from app.services.sam import SamService

WEIGHTS = get_settings().builtin_models_dir / get_settings().sam_model
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="SAM weights not available (run in Docker)")


@pytest.fixture(scope="module")
def scene(tmp_path_factory) -> tuple[Path, dict]:
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(60, 120, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
    masks = {"disc": np.zeros((480, 640), np.uint8), "bar": np.zeros((480, 640), np.uint8)}
    cv2.circle(masks["disc"], (160, 200), 90, 1, -1)
    cv2.rectangle(masks["bar"], (330, 120), (600, 300), 1, -1)
    img[masks["disc"] > 0] = (40, 200, 240)
    img[masks["bar"] > 0] = (230, 80, 60)
    path = tmp_path_factory.mktemp("sam") / "scene.png"
    cv2.imwrite(str(path), img)
    return path, masks


@pytest.fixture(scope="module")
def sam() -> SamService:
    svc = SamService(get_settings().sam_model, cache_size=4)
    svc.load()
    assert svc.status == "ready", svc.error
    return svc


def polygon_iou(polygon, gt: np.ndarray) -> float:
    pred = np.zeros_like(gt)
    cv2.fillPoly(pred, [np.round(np.array(polygon)).astype(np.int32)], 1)
    return float((pred & gt).sum() / (pred | gt).sum())


def test_one_click_segments_object(sam: SamService, scene) -> None:
    path, masks = scene
    p = sam.predict((1, "v"), path, 640, 480, [[160, 200]], [1], None)
    assert p.embed_ms is not None and p.inference_ms < 2000
    assert polygon_iou(p.shape.polygon, masks["disc"]) > 0.9


def test_box_prompt(sam: SamService, scene) -> None:
    path, masks = scene
    p = sam.predict((1, "v"), path, 640, 480, [], [], [325, 115, 605, 305])
    assert p.embed_ms is None  # embedding re-used from the first test
    assert polygon_iou(p.shape.polygon, masks["bar"]) > 0.9
