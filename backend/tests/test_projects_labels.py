"""Projects and user-defined labels via the HTTP API."""

import json

from fastapi.testclient import TestClient


def make_project(client: TestClient, name: str = "Demo") -> dict:
    res = client.post("/api/projects", json={"name": name})
    assert res.status_code == 201, res.text
    return res.json()


# ---------- projects ----------

def test_project_crud(client: TestClient) -> None:
    p = make_project(client, "  Street scenes  ")
    assert p["name"] == "Street scenes"
    assert p["image_count"] == 0 and p["label_count"] == 0

    res = client.patch(f"/api/projects/{p['id']}", json={"name": "Renamed", "description": "x"})
    assert res.json()["name"] == "Renamed" and res.json()["description"] == "x"

    assert [x["id"] for x in client.get("/api/projects").json()] == [p["id"]]

    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert client.get(f"/api/projects/{p['id']}").status_code == 404


def test_project_name_required(client: TestClient) -> None:
    assert client.post("/api/projects", json={"name": ""}).status_code == 422


# ---------- labels ----------

def test_new_project_has_no_labels(client: TestClient) -> None:
    """No built-in labels: a fresh project starts empty."""
    p = make_project(client)
    assert client.get(f"/api/projects/{p['id']}/labels").json() == []


def test_label_create_rename_recolor_delete(client: TestClient) -> None:
    pid = make_project(client)["id"]
    a = client.post(f"/api/projects/{pid}/labels", json={"name": "pothole"}).json()
    b = client.post(f"/api/projects/{pid}/labels", json={"name": "crack", "color": "#00FF00"}).json()
    assert a["color"].startswith("#") and a["color"] != b["color"]  # auto color differs
    assert b["color"] == "#00ff00"
    assert (a["position"], b["position"]) == (0, 1)

    r = client.patch(f"/api/labels/{a['id']}", json={"name": "big pothole", "color": "#123456"}).json()
    assert (r["name"], r["color"]) == ("big pothole", "#123456")

    assert client.delete(f"/api/labels/{b['id']}").status_code == 204
    assert [l["name"] for l in client.get(f"/api/projects/{pid}/labels").json()] == ["big pothole"]
    assert client.get(f"/api/projects/{pid}").json()["label_count"] == 1


def test_label_names_unique_case_insensitive(client: TestClient) -> None:
    pid = make_project(client)["id"]
    client.post(f"/api/projects/{pid}/labels", json={"name": "Car"})
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "car"}).status_code == 409
    # ...but the same name is fine in another project
    other = make_project(client, "Other")["id"]
    assert client.post(f"/api/projects/{other}/labels", json={"name": "car"}).status_code == 201


def test_label_validation(client: TestClient) -> None:
    pid = make_project(client)["id"]
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "   "}).status_code == 422
    assert client.post(f"/api/projects/{pid}/labels", json={"name": "x", "color": "red"}).status_code == 422


def test_reorder_labels(client: TestClient) -> None:
    pid = make_project(client)["id"]
    ids = [client.post(f"/api/projects/{pid}/labels", json={"name": n}).json()["id"] for n in "abc"]
    res = client.put(f"/api/projects/{pid}/labels/order", json={"label_ids": ids[::-1]})
    assert [l["name"] for l in res.json()] == ["c", "b", "a"]
    # Incomplete list is rejected
    assert client.put(f"/api/projects/{pid}/labels/order", json={"label_ids": ids[:2]}).status_code == 422


def test_import_text_and_export(client: TestClient) -> None:
    pid = make_project(client)["id"]
    client.post(f"/api/projects/{pid}/labels", json={"name": "existing"})
    text = "# comment line\nzebra\n\nlion,#AA0000\nEXISTING\n"
    res = client.post(f"/api/projects/{pid}/labels/import", files={"file": ("classes.txt", text)})
    body = res.json()
    assert [l["name"] for l in body["created"]] == ["zebra", "lion"]
    assert body["created"][1]["color"] == "#aa0000"
    assert body["skipped"] == ["EXISTING"]

    txt = client.get(f"/api/projects/{pid}/labels/export?format=txt").text
    assert txt.splitlines() == ["existing", "zebra", "lion"]
    js = client.get(f"/api/projects/{pid}/labels/export").json()
    assert js["labels"][2] == {"name": "lion", "color": "#aa0000", "synonyms": []}


def test_import_json_roundtrip(client: TestClient) -> None:
    src = make_project(client, "A")["id"]
    for n in ("one", "two"):
        client.post(f"/api/projects/{src}/labels", json={"name": n})
    exported = client.get(f"/api/projects/{src}/labels/export").content

    dst = make_project(client, "B")["id"]
    res = client.post(f"/api/projects/{dst}/labels/import", files={"file": ("l.json", exported)})
    assert [l["name"] for l in res.json()["created"]] == ["one", "two"]
    src_colors = [l["color"] for l in json.loads(exported)["labels"]]
    assert [l["color"] for l in res.json()["created"]] == src_colors


def test_import_bad_json(client: TestClient) -> None:
    pid = make_project(client)["id"]
    res = client.post(f"/api/projects/{pid}/labels/import", files={"file": ("l.json", "[1, 2]")})
    assert res.status_code == 422


def test_label_synonyms_roundtrip_through_import_export(client: TestClient) -> None:
    src = client.post("/api/projects", json={"name": "s"}).json()["id"]
    r = client.post(f"/api/projects/{src}/labels", json={"name": "cigarette", "synonyms": ["cigarette butt", "  "]})
    assert r.json()["synonyms"] == ["cigarette butt"]
    bad = client.post(f"/api/projects/{src}/labels", json={"name": "x", "synonyms": [f"s{i}" for i in range(11)]})
    assert bad.status_code == 422
    dst = client.post("/api/projects", json={"name": "d"}).json()["id"]
    exported = client.get(f"/api/projects/{src}/labels/export").content
    client.post(f"/api/projects/{dst}/labels/import", files={"file": ("l.json", exported)})
    assert client.get(f"/api/projects/{dst}/labels").json()[0]["synonyms"] == ["cigarette butt"]
