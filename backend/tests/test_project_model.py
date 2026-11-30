"""Per-project fine-tuning: dataset, background launch, status (no real training here;
the evaluation trains real models, see eval/detector_eval.py ':project')."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.services import project_model
from tests import images_factory as f


@pytest.fixture()
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(project_model, "project_root", lambda pid: tmp_path / "projects" / str(pid))
    return tmp_path


def setup(client: TestClient, n: int, done: int) -> tuple[int, list[int], int]:
    pid = client.post("/api/projects", json={"name": "pm"}).json()["id"]
    label = client.post(f"/api/projects/{pid}/labels", json={"name": "thing"}).json()["id"]
    files = [("files", (f"{i}.png", f.png(40 + i, 30))) for i in range(n)]
    ids = [r["image_id"] for r in client.post(f"/api/projects/{pid}/images", files=files).json()["results"]]
    for iid in ids[:done]:
        box = {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": 4, "y": 5, "w": 10, "h": 8}
        client.put(f"/api/images/{iid}/annotations", json={"revision": 0, "annotations": [box]})
        client.patch(f"/api/images/{iid}", json={"status": "done"})
    return pid, ids, label


def test_status_before_training(client: TestClient, models_dir) -> None:
    pid, _, _ = setup(client, 3, 2)
    st = client.get(f"/api/projects/{pid}/model").json()
    assert st["state"] == "none" and st["done_images"] == 2 and st["min_images"] == 8


def test_training_needs_enough_finished_images(client: TestClient, models_dir) -> None:
    pid, _, _ = setup(client, 3, 3)
    r = client.post(f"/api/projects/{pid}/model/train")
    assert r.status_code == 422 and "at least 8" in r.json()["detail"]


def test_training_writes_yolo_dataset_and_starts_a_process(client: TestClient, models_dir, monkeypatch) -> None:
    launched = {}

    class FakeProc:
        pid = 4242

    def popen(cmd, **kw):
        launched["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr(project_model.subprocess, "Popen", popen)
    monkeypatch.setattr(project_model, "_alive", lambda pid: True)
    pid, _, _ = setup(client, 10, 9)
    st = client.post(f"/api/projects/{pid}/model/train").json()
    assert st["state"] == "training" and st["images"] == 9 and st["names"] == ["thing"]
    assert launched["cmd"][1:3] == ["-m", "app.services.project_model"]
    root = models_dir / "projects" / str(pid) / "dataset"
    labels = sorted((root / "labels").rglob("*.txt"))
    assert len(labels) == 9 and len(list((root / "labels" / "val").glob("*.txt"))) == 2  # 20 % validation
    cls, *v = labels[0].read_text().split()
    v = [float(x) for x in v]
    if project_model.COPY_PASTE > 0:  # copy-paste needs polygons: the box is written as a rectangle
        assert cls == "0" and len(v) == 8 and max(v[1::2]) - min(v[1::2]) == pytest.approx(8 / 30, abs=1e-4)
    else:
        assert cls == "0" and 0 < v[0] < 1 and v[3] == pytest.approx(8 / 30, abs=1e-4)
    # A second request while training is refused.
    assert client.post(f"/api/projects/{pid}/model/train").status_code == 409


def test_label_lines_boxes_outlines_and_rectangles() -> None:
    s = project_model.Sample(None, 100, 50, [(0, 10, 10, 20, 10), (1, 0, 0, 50, 50)],
                             [None, [[0, 0], [50, 0], [25, 50]]])
    boxes = project_model.label_lines(s, polygons=False)
    assert boxes[0].split() == ["0", "0.200000", "0.300000", "0.200000", "0.200000"]
    rect, tri = project_model.label_lines(s, polygons=True)
    assert rect.split() == ["0", "0.100000", "0.200000", "0.300000", "0.200000", "0.300000", "0.400000",
                            "0.100000", "0.400000"]  # box without outline -> its rectangle
    assert tri.split() == ["1", "0.000000", "0.000000", "0.500000", "0.000000", "0.250000", "1.000000"]
    # Samples without any outlines (older callers) work too.
    assert len(project_model.label_lines(project_model.Sample(None, 10, 10, [(0, 1, 1, 2, 2)]), True)[0].split()) == 9


def test_copy_paste_training_pastes_every_object_as_its_box(client: TestClient, models_dir, monkeypatch) -> None:
    """Copy-paste uses rectangles for boxes AND polygons (measured: not worse than outlines)."""
    class FakeProc:
        pid = 4242

    monkeypatch.setattr(project_model.subprocess, "Popen", lambda cmd, **kw: FakeProc())
    monkeypatch.setattr(project_model, "_alive", lambda pid: True)
    monkeypatch.setattr(project_model, "COPY_PASTE", 0.5)
    pid, ids, label = setup(client, 8, 8)
    poly = {"id": str(uuid.uuid4()), "label_id": label, "type": "polygon", "points": [[4, 4], [20, 4], [12, 20]]}
    client.patch(f"/api/images/{ids[0]}", json={"status": "todo"})
    client.put(f"/api/images/{ids[0]}/annotations", json={"revision": 1, "annotations": [poly]})
    client.patch(f"/api/images/{ids[0]}", json={"status": "done"})
    assert client.post(f"/api/projects/{pid}/model/train").json()["state"] == "training"
    lines = [p.read_text().split() for p in (models_dir / "projects" / str(pid) / "dataset" / "labels").rglob("*.txt")]
    assert sorted(len(v) for v in lines) == [9] * 8  # all rectangles, the triangle included
    tri = [v for v in lines if float(v[3]) - float(v[1]) > 0.35]  # triangle's box is 16 px of 40 wide
    assert len(tri) == 1 and float(tri[0][6]) == pytest.approx(20 / 30, abs=1e-4)


def test_dead_training_process_is_reported_as_failed(client: TestClient, models_dir) -> None:
    pid, _, _ = setup(client, 1, 0)
    project_model.write_status(pid, state="training", pid=999999)
    st = client.get(f"/api/projects/{pid}/model").json()
    assert st["state"] == "failed" and "unexpectedly" in st["error"]


def test_project_autolabel_needs_a_trained_model(client: TestClient, models_dir) -> None:
    pid, ids, _ = setup(client, 1, 0)
    r = client.post(f"/api/images/{ids[0]}/autolabel", json={"mode": "project"})
    assert r.status_code == 422 and "No trained project model" in r.json()["detail"]


def test_epochs_scale_with_dataset_size() -> None:
    assert project_model.epochs_for(10) == 60 and project_model.epochs_for(50) == 30 and project_model.epochs_for(500) == 15


def test_deleting_the_project_deletes_its_model(client: TestClient, models_dir) -> None:
    pid, _, _ = setup(client, 1, 0)
    project_model.write_status(pid, state="ready")
    assert (models_dir / "projects" / str(pid)).exists()
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    assert not (models_dir / "projects" / str(pid)).exists()


# ---------- combined mode: which labels the project model handles ----------

def test_class_counts_and_project_classes() -> None:
    s = [project_model.Sample(None, 10, 10, [(0, 1, 1, 2, 2)] * 12 + [(1, 1, 1, 2, 2)] * 3)]
    counts = project_model.class_counts(s, ["cup", "fork"])
    assert counts == {"cup": 12, "fork": 3}
    st = {"names": ["cup", "fork"], "counts": counts}
    # "fork" has too few training boxes, "spoon" was added after training: both go to the label-name detector.
    assert project_model.project_classes(st, ["cup", "fork", "spoon"]) == {"cup"}
    assert project_model.project_classes(st, ["cup", "fork"], min_boxes=3) == {"cup", "fork"}
    # A model trained before counts were stored handles all its classes.
    assert project_model.project_classes({"names": ["cup", "fork"]}, ["cup", "fork", "spoon"]) == {"cup", "fork"}


def test_training_stores_box_counts_and_trigger(client: TestClient, models_dir, monkeypatch) -> None:
    monkeypatch.setattr(project_model.subprocess, "Popen", lambda cmd, **kw: type("P", (), {"pid": 1})())
    monkeypatch.setattr(project_model, "_alive", lambda pid: True)
    pid, _, _ = setup(client, 8, 8)
    st = client.post(f"/api/projects/{pid}/model/train").json()
    assert st["trigger"] == "manual"
    assert json.loads(project_model.status_path(pid).read_text())["counts"] == {"thing": 8}


# ---------- automatic retraining ----------

@pytest.fixture()
def starts(monkeypatch) -> list[tuple]:
    """Record training launches instead of starting processes."""
    calls: list[tuple] = []

    def fake_start(pid, samples, names, trigger="manual", image_ids=None):
        calls.append((pid, len(samples), trigger))
        project_model.write_status(pid, state="training", pid=1, images=len(samples), names=names, trigger=trigger)

    monkeypatch.setattr(project_model, "start", fake_start)
    return calls


def test_auto_retrain_is_off_by_default(client: TestClient, models_dir, starts) -> None:
    pid, _, _ = setup(client, 9, 9)
    assert starts == []
    st = client.get(f"/api/projects/{pid}/model").json()
    assert st["auto_retrain"] is False and st["next_auto_at"] is None


def test_auto_retrain_trains_at_min_images_then_every_ten(client: TestClient, models_dir, starts, monkeypatch) -> None:
    pid = client.post("/api/projects", json={"name": "auto"}).json()["id"]
    assert client.patch(f"/api/projects/{pid}", json={"auto_retrain": True}).json()["auto_retrain"] is True
    label = client.post(f"/api/projects/{pid}/labels", json={"name": "thing"}).json()["id"]
    files = [("files", (f"{i}.png", f.png(40 + i, 30))) for i in range(19)]
    ids = [r["image_id"] for r in client.post(f"/api/projects/{pid}/images", files=files).json()["results"]]

    def finish(iid: int) -> None:
        box = {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": 4, "y": 5, "w": 10, "h": 8}
        client.put(f"/api/images/{iid}/annotations", json={"revision": 0, "annotations": [box]})
        assert client.patch(f"/api/images/{iid}", json={"status": "done"}).status_code == 200

    for iid in ids[:7]:
        finish(iid)
    assert starts == [] and client.get(f"/api/projects/{pid}/model").json()["next_auto_at"] == 8
    finish(ids[7])
    assert starts == [(pid, 8, "auto")]
    # While it trains, more finished images never start a second run.
    finish(ids[8])
    assert len(starts) == 1
    project_model.write_status(pid, state="ready")
    assert client.get(f"/api/projects/{pid}/model").json()["next_auto_at"] == 18
    for iid in ids[9:17]:
        finish(iid)
    assert len(starts) == 1  # 17 done < 18
    finish(ids[17])
    assert starts[-1] == (pid, 18, "auto")
    # Re-marking an image that is already done does not count as newly finished.
    project_model.write_status(pid, state="failed", images=18)
    client.patch(f"/api/images/{ids[0]}", json={"status": "done"})
    assert len(starts) == 2


def test_auto_retrain_never_fails_marking_done(client: TestClient, models_dir, monkeypatch) -> None:
    def broken(*a, **kw):
        raise ValueError("no")

    monkeypatch.setattr(project_model, "start", broken)
    pid, ids, _ = setup(client, 8, 0)
    client.patch(f"/api/projects/{pid}", json={"auto_retrain": True})
    label = client.get(f"/api/projects/{pid}/labels").json()[0]["id"]
    for iid in ids:
        box = {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": 4, "y": 5, "w": 10, "h": 8}
        client.put(f"/api/images/{iid}/annotations", json={"revision": 0, "annotations": [box]})
        assert client.patch(f"/api/images/{iid}", json={"status": "done"}).status_code == 200


def test_manual_mode_projects_never_retrain_automatically(client: TestClient, models_dir, starts) -> None:
    pid = client.post("/api/projects", json={"name": "m"}).json()["id"]
    client.patch(f"/api/projects/{pid}", json={"auto_retrain": True, "annotation_mode": "manual"})
    assert client.get(f"/api/projects/{pid}/model").json()["next_auto_at"] is None
