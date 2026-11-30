"""The REAL open-vocabulary detector on a real photo (Ultralytics' bus.jpg sample).

Runs in Docker (weights baked in); skipped elsewhere.
"""

import pytest

from app.config import get_settings
from app.services.detector import DetectorService

WEIGHTS = get_settings().builtin_models_dir / get_settings().detector_model
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="detector weights not available (run in Docker)")


def test_finds_objects_from_label_names_only() -> None:
    from ultralytics.utils import ASSETS

    svc = DetectorService(get_settings().detector_model, 640)
    svc.load()
    assert svc.status == "ready", svc.error
    run = svc.detect(ASSETS / "bus.jpg", ["person", "bus"])  # 810 x 1080 photo: 4 people + a bus
    confident = [d for d in run.detections if d.score >= 0.5]
    assert sum(d.class_index == 0 for d in confident) >= 3
    assert any(d.class_index == 1 for d in confident)
    bus = next(d for d in confident if d.class_index == 1)
    x, y, w, h = bus.box
    assert w > 600 and 0 <= x and x + w <= 810 and y + h <= 1080  # wide box inside the image
    assert run.inference_ms < 5000

    # Different label names = different classes, without retraining.
    run2 = svc.detect(ASSETS / "bus.jpg", ["vehicle"])
    assert run2.encode_ms is not None
    assert any(d.score >= 0.3 for d in run2.detections)
