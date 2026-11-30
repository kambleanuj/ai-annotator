"""Interaction logging: annotation mode, session reports, effort CSV / summary."""

import csv
import io
import uuid

from fastapi.testclient import TestClient

from app.models import COUNTER_FIELDS
from app.schemas import WorkSessionIn
from tests import images_factory as f


def setup(client: TestClient, n_images: int = 1) -> tuple[int, list[int], int]:
    pid = client.post("/api/projects", json={"name": "Effort test"}).json()["id"]
    files = [("files", (f"img{i}.jpg", f.jpeg(40, 20, color=(10 * i, 30, 30)))) for i in range(n_images)]
    up = client.post(f"/api/projects/{pid}/images", files=files).json()
    iids = [r["image_id"] for r in up["results"]]
    label = client.post(f"/api/projects/{pid}/labels", json={"name": "thing"}).json()["id"]
    return pid, iids, label


def report(client: TestClient, iid: int, sid: str, **counts):
    return client.put(f"/api/images/{iid}/sessions/{sid}", json={"mode": "assisted", **counts})


def save_annotations(client: TestClient, iid: int, label: int, sources: list[str]) -> None:
    anns = [
        {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": 1 + i, "y": 1, "w": 5, "h": 5,
         "source": s, "ai_status": None if s == "manual" else "accepted_unchanged",
         "confidence": None if s == "manual" else 0.9}
        for i, s in enumerate(sources)
    ]
    rev = client.get(f"/api/images/{iid}/annotations").json()["revision"]
    assert client.put(f"/api/images/{iid}/annotations", json={"revision": rev, "annotations": anns}).status_code == 200


def test_schema_has_every_counter() -> None:
    """The API schema, the table and the CSV all use COUNTER_FIELDS."""
    assert set(COUNTER_FIELDS) | {"mode", "annotations_at_end"} == set(WorkSessionIn.model_fields)


# ---------- annotation mode ----------

def test_projects_default_to_assisted_and_can_switch(client: TestClient) -> None:
    pid, _, _ = setup(client)
    assert client.get(f"/api/projects/{pid}").json()["annotation_mode"] == "assisted"
    res = client.patch(f"/api/projects/{pid}", json={"annotation_mode": "manual"})
    assert res.status_code == 200 and res.json()["annotation_mode"] == "manual"
    # Other edits leave the mode alone.
    assert client.patch(f"/api/projects/{pid}", json={"name": "x"}).json()["annotation_mode"] == "manual"
    assert client.patch(f"/api/projects/{pid}", json={"annotation_mode": "robot"}).status_code == 422


def test_manual_mode_refuses_ai_endpoints(client: TestClient) -> None:
    pid, (iid,), _ = setup(client)
    client.patch(f"/api/projects/{pid}", json={"annotation_mode": "manual"})
    for path, body in (
        (f"/api/images/{iid}/sam/prepare", None),
        (f"/api/images/{iid}/sam/predict", {"points": [[5, 5]], "labels": [1]}),
        (f"/api/images/{iid}/autolabel", None),
    ):
        res = client.post(path, json=body)
        assert res.status_code == 403, path
        assert "manual mode" in res.json()["detail"]
    # Back to assisted: no longer refused for that reason.
    client.patch(f"/api/projects/{pid}", json={"annotation_mode": "assisted"})
    assert client.post(f"/api/images/{iid}/autolabel").status_code != 403


# ---------- session reports ----------

def test_report_creates_then_updates_one_row(client: TestClient) -> None:
    pid, (iid,), _ = setup(client)
    sid = str(uuid.uuid4())
    r1 = report(client, iid, sid, active_ms=1000, wall_ms=2000, clicks=3)
    assert r1.status_code == 200, r1.text
    r2 = report(client, iid, sid, active_ms=5000, wall_ms=9000, clicks=10, manual_created=2, annotations_at_end=2)
    body = r2.json()
    assert (body["active_ms"], body["clicks"], body["manual_created"], body["annotations_at_end"]) == (5000, 10, 2, 2)
    sessions = client.get(f"/api/projects/{pid}/sessions").json()
    assert len(sessions) == 1 and sessions[0]["id"] == sid


def test_out_of_order_reports_never_go_backwards(client: TestClient) -> None:
    _, (iid,), _ = setup(client)
    sid = str(uuid.uuid4())
    report(client, iid, sid, active_ms=5000, wall_ms=9000, clicks=10, annotations_at_end=4)
    late = report(client, iid, sid, active_ms=4000, wall_ms=8000, clicks=8, annotations_at_end=3).json()
    assert (late["active_ms"], late["wall_ms"], late["clicks"], late["annotations_at_end"]) == (5000, 9000, 10, 4)


def test_mode_is_fixed_when_session_starts(client: TestClient) -> None:
    _, (iid,), _ = setup(client)
    sid = str(uuid.uuid4())
    report(client, iid, sid, active_ms=1)
    res = client.put(f"/api/images/{iid}/sessions/{sid}", json={"mode": "manual", "active_ms": 2})
    assert res.json()["mode"] == "assisted"


def test_session_id_cannot_move_to_another_image(client: TestClient) -> None:
    _, (a, b), _ = setup(client, 2)
    sid = str(uuid.uuid4())
    report(client, a, sid, active_ms=1)
    assert report(client, b, sid, active_ms=2).status_code == 409


def test_invalid_reports(client: TestClient) -> None:
    _, (iid,), _ = setup(client)
    assert report(client, iid, str(uuid.uuid4()), clicks=-1).status_code == 422
    assert client.put(f"/api/images/{iid}/sessions/not-a-uuid", json={"mode": "manual"}).status_code == 422
    assert report(client, 999999, str(uuid.uuid4())).status_code == 404


def test_sessions_deleted_with_image(client: TestClient) -> None:
    pid, (iid,), _ = setup(client)
    report(client, iid, str(uuid.uuid4()), active_ms=1)
    assert client.delete(f"/api/images/{iid}").status_code == 204
    assert client.get(f"/api/projects/{pid}/sessions").json() == []


# ---------- effort tables ----------

def test_effort_csv_and_summary(client: TestClient) -> None:
    pid, (assisted, manual, mixed, untouched), label = setup(client, 4)
    # assisted image: 2 sessions, 3 annotations (1 manual, 2 from AI)
    report(client, assisted, str(uuid.uuid4()), active_ms=4000, clicks=4, key_presses=2, sam_accepted=1)
    report(client, assisted, str(uuid.uuid4()), active_ms=2000, clicks=2, auto_accepted=1, auto_rejected=3)
    save_annotations(client, assisted, label, ["manual", "sam", "auto"])
    # manual image: 1 session, 2 annotations
    client.put(f"/api/images/{manual}/sessions/{uuid.uuid4()}",
               json={"mode": "manual", "active_ms": 20000, "clicks": 16, "key_presses": 4, "manual_created": 2})
    save_annotations(client, manual, label, ["manual", "manual"])
    # mixed image: one session of each mode
    report(client, mixed, str(uuid.uuid4()), active_ms=1000)
    client.put(f"/api/images/{mixed}/sessions/{uuid.uuid4()}", json={"mode": "manual", "active_ms": 1000})

    res = client.get(f"/api/projects/{pid}/effort.csv")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/csv")
    assert "Effort_test_effort.csv" in res.headers["content-disposition"]
    rows = {int(r["image_id"]): r for r in csv.DictReader(io.StringIO(res.text))}
    a = rows[assisted]
    assert (a["mode"], a["sessions"], a["active_s"], a["clicks"]) == ("assisted", "2", "6.0", "6")
    assert (a["annotations"], a["ann_manual"], a["ann_sam"], a["ann_auto"]) == ("3", "1", "1", "1")
    assert (a["ai_accepted_unchanged"], a["auto_rejected"], a["s_per_annotation"]) == ("2", "3", "2.0")
    assert rows[mixed]["mode"] == "mixed"
    assert (rows[untouched]["mode"], rows[untouched]["sessions"], rows[untouched]["s_per_annotation"]) == ("", "0", "")

    s = client.get(f"/api/projects/{pid}/effort/summary").json()
    by_mode = {m["mode"]: m for m in s["modes"]}
    assert s["mixed_images"] == 1
    assert by_mode["assisted"] == {
        "mode": "assisted", "sessions": 2, "images": 1, "active_s": 6.0, "annotations": 3, "clicks": 6,
        "key_presses": 2, "s_per_image": 6.0, "s_per_annotation": 2.0, "actions_per_annotation": 2.67,
    }
    assert by_mode["manual"]["s_per_annotation"] == 10.0 and by_mode["manual"]["actions_per_annotation"] == 10.0

    raw = list(csv.DictReader(io.StringIO(client.get(f"/api/projects/{pid}/sessions.csv").text)))
    assert len(raw) == 5 and {r["filename"] for r in raw} == {"img0.jpg", "img1.jpg", "img2.jpg"}


def test_empty_project_summary(client: TestClient) -> None:
    pid, _, _ = setup(client)
    s = client.get(f"/api/projects/{pid}/effort/summary").json()
    assert all(m["images"] == 0 and m["s_per_annotation"] is None for m in s["modes"])
    assert client.get("/api/projects/999999/effort.csv").status_code == 404
