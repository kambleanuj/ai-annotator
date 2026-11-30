"""Image upload, listing, navigation, serving and deletion via the HTTP API."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from tests import images_factory as f


def make_project(client: TestClient) -> int:
    return client.post("/api/projects", json={"name": "imgs"}).json()["id"]


def upload(client: TestClient, pid: int, files: list[tuple[str, bytes]]) -> dict:
    res = client.post(f"/api/projects/{pid}/images", files=[("files", (n, d)) for n, d in files])
    assert res.status_code == 200, res.text
    return res.json()


def test_upload_mixed_batch_reports_each_file(client: TestClient) -> None:
    pid = make_project(client)
    body = upload(client, pid, [("a.jpg", f.jpeg()), ("b.png", f.png()), ("bad.jpg", b"nope")])
    assert (body["created"], body["duplicates"], body["errors"]) == (2, 0, 1)
    assert body["results"][2]["status"] == "error"
    assert "readable" in body["results"][2]["message"]


def test_duplicate_upload_is_skipped(client: TestClient) -> None:
    pid = make_project(client)
    data = f.jpeg()
    upload(client, pid, [("a.jpg", data)])
    body = upload(client, pid, [("copy.jpg", data)])
    assert body["duplicates"] == 1 and body["created"] == 0


def test_zip_upload_skips_junk(client: TestClient) -> None:
    pid = make_project(client)
    z = f.zip_of({
        "imgs/one.jpg": f.jpeg(),
        "imgs/two.webp": f.webp(),
        "__MACOSX/imgs/._one.jpg": b"junk",
        ".DS_Store": b"junk",
        "readme.txt": b"hello",
    })
    body = upload(client, pid, [("batch.zip", z)])
    created = [r["filename"] for r in body["results"] if r["status"] == "created"]
    assert created == ["one.jpg", "two.webp"]
    assert body["errors"] == 1  # readme.txt reported, macOS junk silently ignored


def test_rotated_upload_gets_working_copy_with_swapped_size(client: TestClient) -> None:
    pid = make_project(client)
    body = upload(client, pid, [("phone.jpg", f.jpeg(40, 20, orientation=6))])
    img = client.get(f"/api/images/{body['results'][0]['image_id']}").json()
    assert (img["width"], img["height"], img["exif_orientation"]) == (20, 40, 6)

    served = client.get(f"/api/images/{img['id']}/file")
    assert Image.open(io.BytesIO(served.content)).size == (20, 40)
    original = client.get(f"/api/images/{img['id']}/file?variant=original")
    assert original.content == f.jpeg(40, 20, orientation=6)  # original kept byte-for-byte


def test_16bit_served_as_8bit(client: TestClient) -> None:
    pid = make_project(client)
    iid = upload(client, pid, [("scan.png", f.png16())])["results"][0]["image_id"]
    served = Image.open(io.BytesIO(client.get(f"/api/images/{iid}/file").content))
    assert served.mode == "L"
    res = client.get(f"/api/images/{iid}/file?variant=thumb")
    assert res.headers["content-type"] == "image/webp"
    assert Image.open(io.BytesIO(res.content)).format == "WEBP"
    assert client.get(f"/api/images/{iid}/file").headers["content-type"] == "image/png"


def test_list_filter_status_and_progress(client: TestClient) -> None:
    pid = make_project(client)
    ids = [r["image_id"] for r in upload(client, pid, [(f"{i}.png", f.png(10 + i, 10)) for i in range(4)])["results"]]
    client.patch(f"/api/images/{ids[1]}", json={"status": "done"})
    client.patch(f"/api/images/{ids[2]}", json={"status": "in_progress"})
    assert client.patch(f"/api/images/{ids[0]}", json={"status": "bogus"}).status_code == 422

    page = client.get(f"/api/projects/{pid}/images").json()
    assert page["total"] == 4
    assert page["counts"] == {"unlabeled": 2, "in_progress": 1, "done": 1}

    done = client.get(f"/api/projects/{pid}/images?status=done").json()
    assert [i["id"] for i in done["items"]] == [ids[1]] and done["total"] == 1

    proj = client.get(f"/api/projects/{pid}").json()
    assert proj["image_count"] == 4 and proj["status_counts"]["done"] == 1

    paged = client.get(f"/api/projects/{pid}/images?offset=1&limit=2").json()
    assert [i["id"] for i in paged["items"]] == ids[1:3]


def test_neighbors_follow_order_and_filter(client: TestClient) -> None:
    pid = make_project(client)
    ids = [r["image_id"] for r in upload(client, pid, [(f"{i}.png", f.png(10 + i, 10)) for i in range(4)])["results"]]

    n = client.get(f"/api/images/{ids[0]}/neighbors").json()
    assert n == {"prev_id": None, "next_id": ids[1], "index": 1, "total": 4}
    n = client.get(f"/api/images/{ids[3]}/neighbors").json()
    assert (n["prev_id"], n["next_id"], n["index"]) == (ids[2], None, 4)

    client.patch(f"/api/images/{ids[1]}", json={"status": "done"})
    n = client.get(f"/api/images/{ids[0]}/neighbors?status=unlabeled").json()
    assert n["next_id"] == ids[2]  # skips the 'done' image


def test_delete_image_removes_files(client: TestClient) -> None:
    pid = make_project(client)
    iid = upload(client, pid, [("r.jpg", f.jpeg(orientation=6))])["results"][0]["image_id"]
    files = list((get_settings().media_dir / f"project_{pid}").rglob("*.*"))
    assert len(files) == 3  # original + working + thumb

    assert client.delete(f"/api/images/{iid}").status_code == 204
    assert list((get_settings().media_dir / f"project_{pid}").rglob("*.*")) == []
    assert client.get(f"/api/images/{iid}").status_code == 404


def test_delete_project_removes_images_and_folder(client: TestClient) -> None:
    pid = make_project(client)
    iid = upload(client, pid, [("a.jpg", f.jpeg())])["results"][0]["image_id"]
    assert client.delete(f"/api/projects/{pid}").status_code == 204
    assert client.get(f"/api/images/{iid}").status_code == 404
    assert not (get_settings().media_dir / f"project_{pid}").exists()


def test_upload_to_missing_project(client: TestClient) -> None:
    res = client.post("/api/projects/999999/images", files=[("files", ("a.jpg", f.jpeg()))])
    assert res.status_code == 404


def test_file_urls_cache_forever_only_with_matching_version(client: TestClient) -> None:
    """Regression: ids are reused after a DB reset, so id-only URLs must not be cached forever."""
    pid = make_project(client)
    iid = upload(client, pid, [("a.jpg", f.jpeg())])["results"][0]["image_id"]
    version = client.get(f"/api/images/{iid}").json()["file_version"]
    assert len(version) == 32
    good = client.get(f"/api/images/{iid}/file?v={version}")
    assert "immutable" in good.headers["cache-control"]
    assert client.get(f"/api/images/{iid}/file").headers["cache-control"] == "no-cache"
    assert client.get(f"/api/images/{iid}/file?v=stale").headers["cache-control"] == "no-cache"
