"""Saving / loading annotations, revisions, status changes, label deletion."""

import uuid

from fastapi.testclient import TestClient

from tests import images_factory as f


def setup(client: TestClient) -> tuple[int, int, list[int]]:
    """Project with one 40x20 image and two labels."""
    pid = client.post("/api/projects", json={"name": "ann"}).json()["id"]
    up = client.post(f"/api/projects/{pid}/images", files=[("files", ("a.jpg", f.jpeg(40, 20)))]).json()
    iid = up["results"][0]["image_id"]
    labels = [client.post(f"/api/projects/{pid}/labels", json={"name": n}).json()["id"] for n in ("a", "b")]
    return pid, iid, labels


def box(label: int, x=1.0, y=2.0, w=10.0, h=5.0, **kw) -> dict:
    return {"id": str(uuid.uuid4()), "label_id": label, "type": "bbox", "x": x, "y": y, "w": w, "h": h, **kw}


def poly(label: int, pts=None) -> dict:
    return {"id": str(uuid.uuid4()), "label_id": label, "type": "polygon",
            "points": pts or [[1, 1], [20, 1], [10, 15]]}


def save(client: TestClient, iid: int, revision: int, anns: list[dict]):
    return client.put(f"/api/images/{iid}/annotations", json={"revision": revision, "annotations": anns})


def test_empty_image_has_no_annotations(client: TestClient) -> None:
    _, iid, _ = setup(client)
    body = client.get(f"/api/images/{iid}/annotations").json()
    assert body == {"revision": 0, "image_status": "unlabeled", "annotations": []}


def test_save_and_reload(client: TestClient) -> None:
    _, iid, (la, lb) = setup(client)
    b, p = box(la), poly(lb)
    res = save(client, iid, 0, [b, p])
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["revision"] == 1 and body["image_status"] == "in_progress"

    loaded = client.get(f"/api/images/{iid}/annotations").json()["annotations"]
    by_id = {a["id"]: a for a in loaded}
    assert by_id[b["id"]]["area"] == 50 and by_id[b["id"]]["points"] is None
    pa = by_id[p["id"]]
    assert (pa["x"], pa["y"], pa["w"], pa["h"]) == (1, 1, 19, 14)  # bbox computed by server
    assert pa["area"] == 133 and pa["source"] == "manual"


def test_update_and_delete_by_omission(client: TestClient) -> None:
    _, iid, (la, lb) = setup(client)
    b1, b2 = box(la), box(la, x=20)
    save(client, iid, 0, [b1, b2])
    b1_changed = {**b1, "label_id": lb, "w": 5}
    res = save(client, iid, 1, [b1_changed]).json()  # b2 omitted => deleted
    assert len(res["annotations"]) == 1
    a = res["annotations"][0]
    assert (a["id"], a["label_id"], a["w"]) == (b1["id"], lb, 5)


def test_stale_revision_is_rejected(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    save(client, iid, 0, [box(la)])
    res = save(client, iid, 0, [])  # second tab still at revision 0
    assert res.status_code == 409
    assert len(client.get(f"/api/images/{iid}/annotations").json()["annotations"]) == 1


def test_invalid_geometry_rejected_and_nothing_saved(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    res = save(client, iid, 0, [box(la), box(la, x=35, w=10)])  # 2nd exceeds 40 px width
    assert res.status_code == 422
    assert "Annotation #2" in res.json()["detail"]
    assert client.get(f"/api/images/{iid}/annotations").json()["revision"] == 0


def test_label_from_other_project_rejected(client: TestClient) -> None:
    _, iid, _ = setup(client)
    other_pid = client.post("/api/projects", json={"name": "other"}).json()["id"]
    foreign = client.post(f"/api/projects/{other_pid}/labels", json={"name": "x"}).json()["id"]
    assert save(client, iid, 0, [box(foreign)]).status_code == 422


def test_duplicate_ids_rejected(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    b = box(la)
    assert save(client, iid, 0, [b, b]).status_code == 422


def test_status_follows_annotations_but_done_is_kept(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    save(client, iid, 0, [box(la)])
    assert save(client, iid, 1, []).json()["image_status"] == "unlabeled"
    save(client, iid, 2, [box(la)])
    client.patch(f"/api/images/{iid}", json={"status": "done"})
    assert save(client, iid, 3, [box(la, x=3)]).json()["image_status"] == "done"


def test_ai_fields_roundtrip(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    b = box(la, source="auto", ai_status="modified", confidence=0.83)
    a = save(client, iid, 0, [b]).json()["annotations"][0]
    assert (a["source"], a["ai_status"], a["confidence"]) == ("auto", "modified", 0.83)


def test_deleting_used_label_needs_confirmation(client: TestClient) -> None:
    _, iid, (la, lb) = setup(client)
    save(client, iid, 0, [box(la), box(lb)])
    res = client.delete(f"/api/labels/{la}")
    assert res.status_code == 409 and "1 annotation" in res.json()["detail"]
    assert client.delete(f"/api/labels/{la}?force=true").status_code == 204
    remaining = client.get(f"/api/images/{iid}/annotations").json()["annotations"]
    assert [a["label_id"] for a in remaining] == [lb]


def test_deleting_image_deletes_annotations(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    save(client, iid, 0, [box(la)])
    assert client.delete(f"/api/images/{iid}").status_code == 204
    assert client.get(f"/api/images/{iid}/annotations").status_code == 404


def test_deleting_project_with_annotations(client: TestClient) -> None:
    """Regression: project delete must cascade through labels, images and annotations."""
    pid, iid, (la, _) = setup(client)
    save(client, iid, 0, [box(la), poly(la)])
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    assert client.get(f"/api/images/{iid}").status_code == 404


def test_list_order_is_preserved(client: TestClient) -> None:
    """Annotations come back in the order the editor sent them (stable UI/export order)."""
    _, iid, (la, lb) = setup(client)
    anns = [box(la, x=float(i)) for i in range(8)]
    save(client, iid, 0, anns)
    assert [a["id"] for a in client.get(f"/api/images/{iid}/annotations").json()["annotations"]] == [a["id"] for a in anns]
    save(client, iid, 1, anns[::-1])
    assert [a["id"] for a in client.get(f"/api/images/{iid}/annotations").json()["annotations"]] == [a["id"] for a in anns[::-1]]


def test_too_small_shapes_rejected(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    res = save(client, iid, 0, [box(la, w=3, h=10)])
    assert res.status_code == 422 and "minimum is 4 × 4 px" in res.json()["detail"]
    res = save(client, iid, 0, [poly(la, [[1, 1], [3, 1], [2, 15]])])
    assert res.status_code == 422 and "Polygon is only 2 × 14 px" in res.json()["detail"]
    assert save(client, iid, 0, [box(la, w=4, h=4)]).status_code == 200


def test_resizing_below_minimum_rejected(client: TestClient) -> None:
    _, iid, (la, _) = setup(client)
    b = box(la)
    save(client, iid, 0, [b])
    res = save(client, iid, 1, [{**b, "w": 2}])
    assert res.status_code == 422 and "Annotation #1" in res.json()["detail"]


def test_old_small_annotation_can_still_be_saved_unchanged(client: TestClient, db_session) -> None:
    """Annotations stored before the minimum-size rule must not block saving the image."""
    from app.models import Annotation

    _, iid, (la, lb) = setup(client)
    legacy = box(la, w=2, h=2)
    db_session.add(Annotation(id=uuid.UUID(legacy["id"]), image_id=iid, label_id=la, type="bbox",
                              x=1, y=2, w=2, h=2, area=4, source="manual", sort_order=0))
    db_session.commit()
    rev = client.get(f"/api/images/{iid}/annotations").json()["revision"]
    # Unchanged geometry (even with a new label) plus a new normal box: accepted.
    res = save(client, iid, rev, [{**legacy, "label_id": lb}, box(la, x=20)])
    assert res.status_code == 200, res.text
    # Moving it is a change, so now the rule applies.
    res = save(client, iid, rev + 1, [{**legacy, "x": 5}])
    assert res.status_code == 422
