"""End-to-end export tests: annotate via the API, export each format, parse the
zip with independent readers (pycocotools, XML parser, plain text) and check
that coordinates survive the round trip."""

import io
import json
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pycocotools.coco import COCO

from app.services.export_formats import from_voc_bbox, from_yolo_bbox
from tests import images_factory as f

W, H = 40, 20  # deliberately non-square to catch x/y mix-ups

BOX = {"x": 4.0, "y": 2.0, "w": 12.0, "h": 8.0}
POLY = [[20.0, 2.0], [36.0, 4.0], [30.0, 18.0]]


@pytest.fixture()
def project(client: TestClient) -> dict:
    """Project with labels [cat, dog]; image A (done): box=cat + polygon=dog; image B: nothing."""
    pid = client.post("/api/projects", json={"name": "Export test"}).json()["id"]
    cat, dog = (client.post(f"/api/projects/{pid}/labels", json={"name": n}).json()["id"] for n in ("cat", "dog"))
    up = client.post(
        f"/api/projects/{pid}/images",
        files=[("files", ("a.jpg", f.jpeg(W, H))), ("files", ("b.png", f.png(30, 30)))],
    ).json()
    a_id, b_id = (r["image_id"] for r in up["results"])
    res = client.put(f"/api/images/{a_id}/annotations", json={"revision": 0, "annotations": [
        {"id": str(uuid.uuid4()), "label_id": cat, "type": "bbox", **BOX},
        {"id": str(uuid.uuid4()), "label_id": dog, "type": "polygon", "points": POLY},
    ]})
    assert res.status_code == 200, res.text
    client.patch(f"/api/images/{a_id}", json={"status": "done"})
    return {"pid": pid, "a": a_id, "b": b_id}


def download(client: TestClient, pid: int, fmt: str, **params) -> zipfile.ZipFile:
    q = "&".join(f"{k}={str(v).lower()}" for k, v in params.items())
    res = client.get(f"/api/projects/{pid}/export?format={fmt}&{q}")
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "application/zip"
    assert "attachment" in res.headers["content-disposition"]
    return zipfile.ZipFile(io.BytesIO(res.content))


def test_summary(client: TestClient, project: dict) -> None:
    s = client.get(f"/api/projects/{project['pid']}/export/summary").json()
    assert s == {"images": 2, "annotations": 2, "boxes": 1, "polygons": 1, "labels": 2}
    s = client.get(f"/api/projects/{project['pid']}/export/summary?only_done=true").json()
    assert s["images"] == 1


def test_coco_export_loads_in_pycocotools(client: TestClient, project: dict, tmp_path) -> None:
    z = download(client, project["pid"], "coco")
    names = set(z.namelist())
    assert {"annotations.json", "classes.txt", "README.txt", "images/a.jpg", "images/b.png"} <= names
    path = tmp_path / "ann.json"
    path.write_bytes(z.read("annotations.json"))

    coco = COCO(str(path))  # the reference COCO reader
    assert [c["name"] for c in coco.loadCats(coco.getCatIds())] == ["cat", "dog"]
    assert coco.getCatIds() == [1, 2]
    anns = coco.loadAnns(coco.getAnnIds(imgIds=[project["a"]]))
    box = next(a for a in anns if a["category_id"] == 1)
    poly = next(a for a in anns if a["category_id"] == 2)
    assert box["bbox"] == [4, 2, 12, 8] and box["area"] == 96
    assert poly["segmentation"] == [[c for p in POLY for c in p]]
    assert poly["bbox"] == [20, 2, 16, 16]
    for a in anns:  # every annotation can be rasterised to a mask of the right size
        assert coco.annToMask(a).shape == (H, W)
    assert coco.getAnnIds(imgIds=[project["b"]]) == []  # unannotated image still listed
    assert coco.loadImgs([project["a"]])[0]["width"] == W


def test_yolo_detection_roundtrip(client: TestClient, project: dict) -> None:
    z = download(client, project["pid"], "yolo_det")
    data = yaml.safe_load(z.read("data.yaml"))
    assert data["names"] == {0: "cat", 1: "dog"} and data["train"] == "images/train"
    lines = z.read("labels/train/a.txt").decode().split("\n")
    rows = [list(map(float, l.split())) for l in lines if l]
    assert [int(r[0]) for r in rows] == [0, 1]
    back = from_yolo_bbox(*rows[0][1:], W, H)
    assert back == pytest.approx((BOX["x"], BOX["y"], BOX["w"], BOX["h"]), abs=1e-4)
    # polygon exported as its bounding box
    assert from_yolo_bbox(*rows[1][1:], W, H) == pytest.approx((20, 2, 16, 16), abs=1e-4)
    assert z.read("labels/train/b.txt") == b""  # background image: empty label file
    assert "images/train/a.jpg" in z.namelist()
    assert "bounding boxes" in z.read("README.txt").decode()


def test_yolo_segmentation_roundtrip(client: TestClient, project: dict) -> None:
    z = download(client, project["pid"], "yolo_seg")
    rows = [list(map(float, l.split())) for l in z.read("labels/train/a.txt").decode().splitlines()]
    def pixels(row: list[float]) -> list[float]:  # flat x, y, x, y ... back in pixels
        return [v * (W if i % 2 == 0 else H) for i, v in enumerate(row[1:])]

    assert pixels(rows[0]) == pytest.approx([4, 2, 16, 2, 16, 10, 4, 10], abs=1e-4)  # box -> 4 corners
    assert pixels(rows[1]) == pytest.approx([c for p in POLY for c in p], abs=1e-4)


def test_voc_export(client: TestClient, project: dict) -> None:
    z = download(client, project["pid"], "voc")
    root = ET.fromstring(z.read("Annotations/a.xml"))
    assert root.findtext("filename") == "a.jpg"
    assert (root.findtext("size/width"), root.findtext("size/height"), root.findtext("size/depth")) == ("40", "20", "3")
    objs = root.findall("object")
    assert [o.findtext("name") for o in objs] == ["cat", "dog"]
    bb = [int(objs[0].findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
    assert bb == [5, 3, 16, 10]  # 1-based inclusive
    assert from_voc_bbox(*bb) == (4, 2, 12, 8)
    assert z.read("ImageSets/Main/default.txt").decode().split() == ["a", "b"]
    assert "JPEGImages/a.jpg" in z.namelist()


def test_only_done_and_without_images(client: TestClient, project: dict) -> None:
    z = download(client, project["pid"], "coco", only_done=True, include_images=False)
    doc = json.loads(z.read("annotations.json"))
    assert [i["id"] for i in doc["images"]] == [project["a"]]
    assert not any(n.startswith("images/") for n in z.namelist())
    assert "NOT included" in z.read("README.txt").decode()


def test_exported_image_matches_coordinate_space(client: TestClient) -> None:
    """A rotated phone photo is exported upright: file size == annotation coordinate space."""
    from PIL import Image

    pid = client.post("/api/projects", json={"name": "rot"}).json()["id"]
    client.post(f"/api/projects/{pid}/images", files=[("files", ("phone.jpg", f.jpeg(40, 20, orientation=6)))])
    z = download(client, pid, "coco")
    img = Image.open(io.BytesIO(z.read("images/phone.jpg")))
    meta = json.loads(z.read("annotations.json"))["images"][0]
    assert img.size == (meta["width"], meta["height"]) == (20, 40)


def test_duplicate_and_unsafe_filenames_made_unique(client: TestClient) -> None:
    pid = client.post("/api/projects", json={"name": "names"}).json()["id"]
    up = client.post(f"/api/projects/{pid}/images", files=[
        ("files", ("my photo (1).jpg", f.jpeg(10, 10, color=(1, 2, 3)))),
        ("files", ("my photo (1).jpg", f.jpeg(10, 10, color=(9, 8, 7)))),
    ]).json()
    second = up["results"][1]["image_id"]
    names = sorted(n for n in download(client, pid, "voc").namelist() if n.startswith("JPEGImages/"))
    assert names == ["JPEGImages/my_photo_1.jpg", f"JPEGImages/my_photo_1_{second}.jpg"]


def test_bad_format_rejected(client: TestClient, project: dict) -> None:
    assert client.get(f"/api/projects/{project['pid']}/export?format=xml").status_code == 422
    assert client.get("/api/projects/999999/export?format=coco").status_code == 404


@pytest.mark.parametrize(("fmt", "task"), [("yolo_det", "detect"), ("yolo_seg", "segment")])
def test_yolo_export_loads_in_ultralytics(client: TestClient, project: dict, tmp_path, fmt: str, task: str) -> None:
    """Regression: the exported dataset must load with Ultralytics' own dataset code
    (a relative `path:` in data.yaml used to be resolved against the working directory)."""
    pytest.importorskip("ultralytics")
    from ultralytics.data import YOLODataset
    from ultralytics.data.utils import check_det_dataset

    download(client, project["pid"], fmt).extractall(tmp_path)
    info = check_det_dataset(str(tmp_path / "data.yaml"))
    assert info["nc"] == 2 and info["names"] == {0: "cat", 1: "dog"}
    labels = YOLODataset(img_path=info["train"], data=info, task=task, imgsz=64, augment=False).get_labels()
    by_name = {Path(lb["im_file"]).name: lb for lb in labels}
    assert set(by_name) == {"a.jpg", "b.png"}
    a = by_name["a.jpg"]
    assert a["cls"].ravel().tolist() == [0, 1]
    # Ultralytics' normalised xywh for the box (4, 2, 12, 8) on a 40 x 20 image
    assert a["bboxes"][0].tolist() == pytest.approx([10 / 40, 6 / 20, 12 / 40, 8 / 20], abs=1e-5)
    if task == "segment":
        assert len(a["segments"]) == 2
    assert len(by_name["b.png"]["cls"]) == 0  # background image
