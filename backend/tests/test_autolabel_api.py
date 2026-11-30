"""Auto-label endpoint with a fake detector model (fast, no weights needed).

The fake mimics Ultralytics' YOLO-World object: `model.set_classes(...)` encodes
label names (counted), `predict(...)` returns boxes / scores / class indices.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.detector import DetectorService, get_detector_service
from tests import images_factory as f


class _Arr:
    def __init__(self, a) -> None:
        self.a = np.asarray(a)

    def cpu(self) -> "_Arr":
        return self

    def numpy(self) -> np.ndarray:
        return self.a


class FakeInner:
    def __init__(self) -> None:
        self.encoded: list[list[str]] = []
        self.names: list[str] = []

    def set_classes(self, names, cache_clip_model=False) -> None:
        assert cache_clip_model is True  # the text encoder must stay loaded
        self.encoded.append(list(names))


class FakeWorld:
    def __init__(self) -> None:
        self.model = FakeInner()
        self.predictor = "stale"
        self.calls: list[dict] = []

    def predict(self, img, **kw):
        self.calls.append(kw)
        h, w = img.shape[:2]
        # class 0 twice (one partly outside the image), class 1 once, plus a degenerate box
        dets = [([2, 2, 10, 8], 0.9, 0), ([w - 5, 1, w + 20, 6], 0.4, 0), ([1, 1, 5, 5], 0.7, 1), ([3, 3, 3.5, 3.2], 0.5, 0)]
        nc = len(self.model.encoded[-1])  # like a real model: class indices < number of classes
        dets = [d for d in dets if d[2] < nc]
        return [SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=_Arr([d[0] for d in dets]), conf=_Arr([d[1] for d in dets]), cls=_Arr([d[2] for d in dets])
            ),
            masks=None,
        )]


@pytest.fixture()
def detector() -> DetectorService:
    svc = DetectorService("yolov8s-worldv2.pt", imgsz=640)
    svc._model = FakeWorld()
    svc.status, svc.device = "ready", "cpu"
    svc._ready.set()
    app.dependency_overrides[get_detector_service] = lambda: svc
    yield svc
    app.dependency_overrides.pop(get_detector_service, None)


def setup(client: TestClient, labels=("cat", "dog")) -> tuple[int, int, list[int]]:
    pid = client.post("/api/projects", json={"name": "auto"}).json()["id"]
    ids = [client.post(f"/api/projects/{pid}/labels", json={"name": n}).json()["id"] for n in labels]
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("a.png", f.png(40, 30)))]).json()["results"][0]["image_id"]
    return pid, iid, ids


def test_uses_project_label_names_and_maps_back_to_label_ids(client: TestClient, detector: DetectorService) -> None:
    _, iid, (cat, dog) = setup(client)
    res = client.post(f"/api/images/{iid}/autolabel", json={"background": False}).json()
    assert detector._model.model.encoded == [["cat", "dog"]]  # the ONLY class names come from the project
    assert detector._model.predictor is None  # predictor rebuilt after classes changed
    assert [(s["label_id"], s["score"]) for s in res["suggestions"]] == [(cat, 0.9), (dog, 0.7), (cat, 0.4)]
    assert res["suggestions"][0]["bbox"] == [2, 2, 8, 6]  # xyxy -> xywh
    assert res["suggestions"][2]["bbox"] == [35, 1, 5, 5]  # clipped to the 40 px wide image
    assert res["encode_ms"] is not None and res["model"] == "yolov8s-worldv2.pt"
    assert detector._model.calls[-1]["conf"] == 0.01  # low floor; the UI slider filters


def test_label_names_encoded_only_when_they_change(client: TestClient, detector: DetectorService) -> None:
    pid, iid, _ = setup(client)
    client.post(f"/api/images/{iid}/autolabel", json={"background": False})
    again = client.post(f"/api/images/{iid}/autolabel", json={"background": False}).json()
    assert again["encode_ms"] is None and len(detector._model.model.encoded) == 1
    client.post(f"/api/projects/{pid}/labels", json={"name": "bird"})
    client.post(f"/api/images/{iid}/autolabel", json={"background": False})
    assert detector._model.model.encoded[-1] == ["cat", "dog", "bird"]


def test_subset_of_labels(client: TestClient, detector: DetectorService) -> None:
    _, iid, (_, dog) = setup(client)
    res = client.post(f"/api/images/{iid}/autolabel", json={"label_ids": [dog], "background": False}).json()
    assert detector._model.model.encoded[-1] == ["dog"]
    assert {s["label_id"] for s in res["suggestions"]} == {dog}


def test_no_labels(client: TestClient, detector: DetectorService) -> None:
    _, iid, _ = setup(client, labels=())
    res = client.post(f"/api/images/{iid}/autolabel")
    assert res.status_code == 422 and "no labels" in res.json()["detail"]


def test_nothing_is_saved(client: TestClient, detector: DetectorService) -> None:
    _, iid, _ = setup(client)
    client.post(f"/api/images/{iid}/autolabel")
    assert client.get(f"/api/images/{iid}/annotations").json()["annotations"] == []


def test_not_ready_gives_503(client: TestClient) -> None:
    svc = DetectorService("x.pt", 640)
    svc.status, svc.error = "error", "no weights"
    svc._ready.set()
    app.dependency_overrides[get_detector_service] = lambda: svc
    try:
        _, iid, _ = setup(client)
        res = client.post(f"/api/images/{iid}/autolabel")
        assert res.status_code == 503 and "no weights" in res.json()["detail"]
    finally:
        app.dependency_overrides.pop(get_detector_service, None)


def test_detections_below_minimum_size_are_dropped(client: TestClient, detector: DetectorService) -> None:
    """A 3 x 3 px detection could never be saved (MIN_SIZE_PX = 4), so it is not suggested."""
    _, iid, (cat, _) = setup(client)
    tiny = [([20, 20, 23, 23], 0.95, 0), ([2, 2, 10, 8], 0.9, 0)]
    detector._model.predict = lambda img, **kw: [SimpleNamespace(
        boxes=SimpleNamespace(xyxy=_Arr([d[0] for d in tiny]), conf=_Arr([d[1] for d in tiny]), cls=_Arr([d[2] for d in tiny])),
        masks=None,
    )]
    res = client.post(f"/api/images/{iid}/autolabel").json()
    assert [(s["label_id"], s["bbox"]) for s in res["suggestions"]] == [(cat, [2, 2, 8, 6])]


# ---------- Phase 9b: synonyms, merging, group boxes, tiles ----------

from app.services.detector import Detection, drop_group_boxes, merge_duplicates  # noqa: E402


def test_synonyms_are_extra_prompts_mapped_back_to_their_label(client: TestClient, detector: DetectorService) -> None:
    pid, iid, (cat, dog) = setup(client)
    client.patch(f"/api/labels/{cat}", json={"synonyms": ["kitten", " Kitten ", "cat"]})  # cleaned: ["kitten"]
    assert client.get(f"/api/projects/{pid}/labels").json()[0]["synonyms"] == ["kitten"]
    res = client.post(f"/api/images/{iid}/autolabel").json()
    assert detector._model.model.encoded[-1][:3] == ["cat", "kitten", "dog"]  # then the hidden names
    # Fake class 1 is now "kitten" -> reported as cat; class 2 ("dog") does not occur in the fake.
    assert {s["label_id"] for s in res["suggestions"]} == {cat}


def det(c: int, score: float, box: tuple) -> Detection:
    return Detection(c, score, box, None)


def test_merge_duplicates_keeps_best_per_class() -> None:
    dets = [det(0, 0.5, (0, 0, 10, 10)), det(0, 0.9, (1, 0, 10, 10)), det(1, 0.4, (0, 0, 10, 10))]
    out = merge_duplicates(dets)
    assert [(d.class_index, d.score) for d in out] == [(0, 0.9), (1, 0.4)]


def test_group_box_dropped_only_when_it_wraps_several_objects() -> None:
    big = det(0, 0.6, (0, 0, 90, 90))
    small = [det(0, 0.5, (10, 10, 10, 10)), det(0, 0.5, (50, 50, 10, 10))]
    assert big not in drop_group_boxes([big, *small], 100, 100)
    assert big in drop_group_boxes([big, small[0]], 100, 100)  # one object inside: a close-up, kept
    assert big in drop_group_boxes([big, det(1, 0.5, (10, 10, 10, 10)), det(1, 0.5, (50, 50, 10, 10))], 100, 100)


def test_background_names_skip_words_the_project_uses() -> None:
    from app.services.detector import BACKGROUND_NAMES, background_names

    left = background_names(["plastic bottle", "Cars", "bus"])
    assert "bottle" not in left and "car" not in left and "bus" not in left
    assert "truck" in left and len(left) == len(BACKGROUND_NAMES) - 3


def test_background_box_removes_the_look_alike_and_is_never_returned() -> None:
    from app.services.detector import suppress_background

    bus = det(0, 0.4, (0, 0, 20, 10))  # really a car: the hidden "car" box is more confident
    person = det(1, 0.8, (30, 0, 5, 10))
    car = det(-1, 0.7, (1, 0, 20, 10))
    weak_car = det(-1, 0.6, (30, 0, 5, 10))  # less sure than the person: the person stays
    assert suppress_background([bus, person, car, weak_car]) == [person]


def test_background_names_are_hidden_extra_prompts(detector: DetectorService, tmp_path) -> None:
    from PIL import Image as PILImage

    path = tmp_path / "a.png"
    PILImage.new("RGB", (40, 30)).save(path)
    run = detector.detect(path, ["cat"], background=True)
    encoded = detector._model.model.encoded[-1]
    assert encoded[0] == "cat" and "car" in encoded and "cat" not in encoded[1:]
    # Fake class 1 is now a hidden name with a box at (1, 1): only the label's own boxes come back.
    assert run.detections and all(d.class_index == 0 for d in run.detections)
    assert detector._model.calls[-1]["max_det"] == 300  # room for the hidden boxes


def test_hidden_names_default_on_for_everyday_labels_only(client: TestClient, detector: DetectorService) -> None:
    from app.services.detector import everyday_labels

    assert everyday_labels(["person", "bus", "shoe", "window"]) and everyday_labels(["Cars", "lamp post"])
    assert not everyday_labels(["missing texture", "stretched polygon", "corrupted pixels", "flickering stripes"])
    assert not everyday_labels(["bottle", "bottle cap", "pop tab", "straw", "lid"])  # 1 of 5
    _, iid, _ = setup(client)  # cat, dog: everyday
    assert client.post(f"/api/images/{iid}/autolabel").json()["background"] is True
    assert len(detector._model.model.encoded[-1]) > 2
    assert client.post(f"/api/images/{iid}/autolabel", json={"background": False}).json()["background"] is False
    assert detector._model.model.encoded[-1] == ["cat", "dog"]


def test_tiles_search_zoomed_in_parts(client: TestClient, detector: DetectorService) -> None:
    _, iid, _ = setup(client)
    detector._model.calls.clear()
    client.post(f"/api/images/{iid}/autolabel", json={"tiles": True})
    assert len(detector._model.calls) == 5  # full image + 2 x 2 tiles


def test_examples_mode_uses_boxes_from_other_images(client: TestClient, detector: DetectorService, monkeypatch) -> None:
    """'Find more like this': example boxes come from OTHER images of the project,
    only labels with examples are searched, and their embeddings are used."""
    import uuid

    import app.api.ai as ai

    pid, iid, (cat, dog) = setup(client)
    r = client.post(f"/api/images/{iid}/autolabel", json={"mode": "examples"})
    assert r.status_code == 422 and "No examples yet" in r.json()["detail"]

    other = client.post(f"/api/projects/{pid}/images", files=[("files", ("b.png", f.png(41, 30)))]).json()
    oid = other["results"][0]["image_id"]
    box = {"id": str(uuid.uuid4()), "label_id": dog, "type": "bbox", "x": 5, "y": 5, "w": 10, "h": 8}
    assert client.put(f"/api/images/{oid}/annotations", json={"revision": 0, "annotations": [box]}).status_code == 200

    seen = {}

    def fake_embeddings(names, examples):
        seen["names"], seen["examples"] = names, examples
        return "EMB"

    monkeypatch.setattr(detector, "example_embeddings", fake_embeddings)
    real_detect = detector.detect

    def detect(path, names, **kw):
        seen["embeddings"] = kw.get("embeddings")
        return real_detect(path, names, **{k: v for k, v in kw.items() if k != "embeddings"})

    monkeypatch.setattr(detector, "detect", detect)
    monkeypatch.setattr(ai, "examples_service", lambda: detector)
    ai._example_cache.clear()
    res = client.post(f"/api/images/{iid}/autolabel", json={"mode": "examples"}).json()
    assert seen["names"] == ["dog"] and seen["embeddings"] == "EMB"
    (path, b), = seen["examples"][0]
    assert b == [5, 5, 15, 13] and res["examples_used"] == {str(dog): 1} and res["mode"] == "examples"


# ---------- learned thresholds ----------

from app.services.thresholds import learn_threshold  # noqa: E402


def test_learn_threshold_separates_accepts_from_rejects() -> None:
    scores = [0.9, 0.8, 0.7, 0.6, 0.5] * 2 + [0.2, 0.15, 0.1, 0.08, 0.05] * 2
    accepted = [True] * 10 + [False] * 10
    assert learn_threshold(scores, accepted) == 0.5
    assert learn_threshold(scores[:10], accepted[:10]) is None  # too few decisions
    assert learn_threshold([0.5] * 25, [True] * 25) is None  # no rejects at all


def test_feedback_and_thresholds_endpoints(client: TestClient) -> None:
    pid, iid, (cat, dog) = setup(client)
    items = [{"label_id": cat, "score": s / 100, "accepted": s >= 30} for s in range(5, 55, 2)]
    assert client.post(f"/api/images/{iid}/autolabel/feedback", json={"items": items}).status_code == 204
    th = {t["label_id"]: t for t in client.get(f"/api/projects/{pid}/autolabel/thresholds").json()}
    assert th[cat]["decisions"] == 25 and th[cat]["threshold"] == 0.31
    assert th[dog] == {"label_id": dog, "decisions": 0, "accepted": 0, "threshold": None}
    other = client.post("/api/projects", json={"name": "x"}).json()["id"]
    foreign = client.post(f"/api/projects/{other}/labels", json={"name": "z"}).json()["id"]
    bad = client.post(f"/api/images/{iid}/autolabel/feedback", json={"items": [{"label_id": foreign, "score": 0.5, "accepted": True}]})
    assert bad.status_code == 422


# ---------- combined: project model for well-trained labels, names for the rest ----------

def test_combined_mode_splits_labels_between_project_model_and_names(
    client: TestClient, detector: DetectorService, tmp_path, monkeypatch
) -> None:
    from app.services import project_model

    monkeypatch.setattr(project_model, "project_root", lambda pid: tmp_path / str(pid))
    pid, iid, (cat, dog, bird) = setup(client, labels=("cat", "dog", "bird"))
    # Trained on cat (many boxes) and dog (too few); "bird" was added later.
    project_model.write_status(pid, state="ready", images=20, names=["cat", "dog"], counts={"cat": 40, "dog": 2})
    monkeypatch.setattr(project_model, "detect", lambda p, path, **kw: [(0, 0.8, (1, 1, 20, 20)), (1, 0.7, (5, 5, 9, 9))])
    r = client.post(f"/api/images/{iid}/autolabel", json={"mode": "combined", "background": False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label_sources"] == {str(cat): "project", str(dog): "names", str(bird): "names"}
    # The open-vocabulary detector only searched the labels the project model does not handle.
    assert detector._model.model.encoded[-1] == ["dog", "bird"]
    by_label = {}
    for s in body["suggestions"]:
        by_label.setdefault(s["label_id"], []).append(s["score"])
    assert by_label[cat] == [0.8]  # project model's cat box; its dog box is dropped (dog -> names)
    assert dog in by_label and 0.7 not in by_label[dog]
    assert [s["score"] for s in body["suggestions"]] == sorted((s["score"] for s in body["suggestions"]), reverse=True)


def test_combined_mode_needs_a_trained_model(client: TestClient, detector: DetectorService, tmp_path, monkeypatch) -> None:
    from app.services import project_model

    monkeypatch.setattr(project_model, "project_root", lambda pid: tmp_path / str(pid))
    _, iid, _ = setup(client)
    r = client.post(f"/api/images/{iid}/autolabel", json={"mode": "combined"})
    assert r.status_code == 422 and "No trained project model" in r.json()["detail"]
