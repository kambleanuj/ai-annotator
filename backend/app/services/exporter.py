"""Build a dataset zip (images + annotations) in a standard format.

Coordinate maths lives in `export_formats.py`; this module only gathers data
from the database and writes files into the zip.

Zip layouts (all also contain README.txt and classes.txt):

    COCO       images/<file>             annotations.json
    YOLO det   images/train/<file>       labels/train/<stem>.txt   data.yaml
    YOLO seg   images/train/<file>       labels/train/<stem>.txt   data.yaml
    VOC        JPEGImages/<file>         Annotations/<stem>.xml    ImageSets/Main/default.txt

The exported images are the *working images* (EXIF rotation applied,
8-bit), because that is the pixel grid all coordinates refer to.
"""

import enum
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import BinaryIO

import yaml
from PIL import Image as PILImage
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Annotation, Image, ImageStatus, Label, Project
from app.services import storage
from app.services.export_formats import (
    box_as_polygon,
    coco_bbox,
    coco_segmentation,
    voc_bbox,
    yolo_bbox,
    yolo_line,
    yolo_polygon,
)


class ExportFormat(str, enum.Enum):
    coco = "coco"
    yolo_det = "yolo_det"
    yolo_seg = "yolo_seg"
    voc = "voc"


FORMAT_TITLES = {
    ExportFormat.coco: "COCO JSON (boxes + polygons)",
    ExportFormat.yolo_det: "YOLO detection (boxes)",
    ExportFormat.yolo_seg: "YOLO segmentation (polygons)",
    ExportFormat.voc: "Pascal VOC XML (boxes)",
}


@dataclass
class ExportData:
    project: Project
    labels: list[Label]  # in user order; YOLO class id = index, COCO category id = index + 1
    images: list[Image]
    annotations: dict[int, list[Annotation]]  # image_id -> annotations
    filenames: dict[int, str] = field(default_factory=dict)  # image_id -> unique file name in the zip


@dataclass
class ExportSummary:
    images: int
    annotations: int
    boxes: int
    polygons: int
    labels: int


def collect(db: Session, project: Project, only_done: bool) -> ExportData:
    labels = list(db.scalars(
        select(Label).where(Label.project_id == project.id).order_by(Label.position, Label.id)
    ))
    q = select(Image).where(Image.project_id == project.id)
    if only_done:
        q = q.where(Image.status == ImageStatus.done.value)
    images = list(db.scalars(q.order_by(Image.id)))

    anns: dict[int, list[Annotation]] = defaultdict(list)
    if images:
        rows = db.scalars(
            select(Annotation)
            .where(Annotation.image_id.in_([i.id for i in images]))
            .order_by(Annotation.image_id, Annotation.sort_order, Annotation.id)
        )
        for a in rows:
            anns[a.image_id].append(a)
    data = ExportData(project, labels, images, dict(anns))
    data.filenames = unique_filenames(images)
    return data


def summarize(data: ExportData) -> ExportSummary:
    all_anns = [a for lst in data.annotations.values() for a in lst]
    return ExportSummary(
        images=len(data.images),
        annotations=len(all_anns),
        boxes=sum(a.type == "bbox" for a in all_anns),
        polygons=sum(a.type == "polygon" for a in all_anns),
        labels=len(data.labels),
    )


_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def unique_filenames(images: list[Image]) -> dict[int, str]:
    """Safe, unique file names: the original stem (sanitised) + the working
    image's extension; a "_<id>" suffix is added when two images collide."""
    names: dict[int, str] = {}
    used: set[str] = set()
    for img in images:
        stem = img.original_filename.rsplit(".", 1)[0]
        stem = _UNSAFE.sub("_", stem).strip("._") or f"image_{img.id}"
        ext = storage.working_path(img).suffix.lower()
        name = f"{stem}{ext}"
        if name.lower() in used:
            name = f"{stem}_{img.id}{ext}"
        used.add(name.lower())
        names[img.id] = name
    return names


def _stem(name: str) -> str:
    return name.rsplit(".", 1)[0]


def _readme(data: ExportData, fmt: ExportFormat, only_done: bool, include_images: bool) -> str:
    s = summarize(data)
    lines = [
        f"Project: {data.project.name}",
        f"Format:  {FORMAT_TITLES[fmt]}",
        f"Created: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Images:  {s.images}{' (only images marked done)' if only_done else ''}"
        f"{'' if include_images else ' - image files NOT included'}",
        f"Annotations: {s.annotations} ({s.boxes} boxes, {s.polygons} polygons)",
        "",
        "Coordinates refer to the exported images: EXIF rotation already applied,",
        "high bit-depth images converted to 8-bit. Origin is the top-left corner.",
    ]
    if fmt in (ExportFormat.yolo_det, ExportFormat.voc) and s.polygons:
        lines.append("Note: this format stores boxes only; polygons were exported as their bounding boxes.")
    if fmt == ExportFormat.yolo_seg and s.boxes:
        lines.append("Note: boxes were exported as 4-point polygons (YOLO segmentation needs polygons).")
    if fmt == ExportFormat.coco and s.boxes:
        lines.append("Note: box annotations carry their rectangle as `segmentation` so every entry is valid for masks.")
    if fmt in (ExportFormat.yolo_det, ExportFormat.yolo_seg):
        lines.append("All images are in the 'train' split; data.yaml uses it for 'val' too. Split as needed.")
    if fmt == ExportFormat.voc:
        lines.append("VOC boxes are integer, 1-based, inclusive pixel corners (official VOC convention).")
    return "\n".join(lines) + "\n"


# ---------------- per-format writers ----------------

def _write_coco(z: zipfile.ZipFile, data: ExportData) -> None:
    cat_id = {l.id: i + 1 for i, l in enumerate(data.labels)}
    images, annotations = [], []
    next_id = 1
    for img in data.images:
        images.append({"id": img.id, "file_name": data.filenames[img.id], "width": img.width, "height": img.height})
        for a in data.annotations.get(img.id, []):
            seg = a.points if a.type == "polygon" else box_as_polygon(a.x, a.y, a.w, a.h)
            annotations.append({
                "id": next_id,
                "image_id": img.id,
                "category_id": cat_id[a.label_id],
                "bbox": coco_bbox(a.x, a.y, a.w, a.h),
                "area": round(a.area, 2),
                "segmentation": coco_segmentation(seg),
                "iscrowd": 0,
                # Extra keys are ignored by COCO tools but keep provenance:
                "attributes": {"type": a.type, "source": a.source, "uuid": str(a.id)},
            })
            next_id += 1
    doc = {
        "info": {
            "description": data.project.name,
            "date_created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cat_id[l.id], "name": l.name, "supercategory": "none"} for l in data.labels],
    }
    z.writestr("annotations.json", json.dumps(doc, indent=1, ensure_ascii=False))


def _write_yolo(z: zipfile.ZipFile, data: ExportData, segmentation: bool) -> None:
    cls = {l.id: i for i, l in enumerate(data.labels)}
    for img in data.images:
        lines = []
        for a in data.annotations.get(img.id, []):
            if segmentation:
                pts = a.points if a.type == "polygon" else box_as_polygon(a.x, a.y, a.w, a.h)
                lines.append(yolo_line(cls[a.label_id], yolo_polygon(pts, img.width, img.height)))
            else:
                lines.append(yolo_line(cls[a.label_id], yolo_bbox(a.x, a.y, a.w, a.h, img.width, img.height)))
        # An empty file marks an image with no objects (a "background" image).
        z.writestr(f"labels/train/{_stem(data.filenames[img.id])}.txt", "\n".join(lines) + ("\n" if lines else ""))
    # No "path" key on purpose: Ultralytics resolves a relative "path" against the
    # current working directory, but WITHOUT it uses the folder containing
    # data.yaml, so the extracted zip works from anywhere (verified in tests).
    data_yaml = {
        "train": "images/train",
        "val": "images/train",
        "names": {i: l.name for i, l in enumerate(data.labels)},
    }
    z.writestr("data.yaml", yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True))


def _image_depth(img: Image) -> int:
    try:
        with PILImage.open(storage.working_path(img)) as im:
            return {"L": 1, "RGBA": 4}.get(im.mode, 3)
    except OSError:
        return 3


def _write_voc(z: zipfile.ZipFile, data: ExportData) -> None:
    names = {l.id: l.name for l in data.labels}
    for img in data.images:
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "JPEGImages"
        ET.SubElement(root, "filename").text = data.filenames[img.id]
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img.width)
        ET.SubElement(size, "height").text = str(img.height)
        ET.SubElement(size, "depth").text = str(_image_depth(img))
        ET.SubElement(root, "segmented").text = "0"
        for a in data.annotations.get(img.id, []):
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = names[a.label_id]
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            xmin, ymin, xmax, ymax = voc_bbox(a.x, a.y, a.w, a.h, img.width, img.height)
            bb = ET.SubElement(obj, "bndbox")
            for tag, v in (("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)):
                ET.SubElement(bb, tag).text = str(v)
        ET.indent(root)
        z.writestr(f"Annotations/{_stem(data.filenames[img.id])}.xml",
                   ET.tostring(root, encoding="unicode", xml_declaration=True))
    z.writestr("ImageSets/Main/default.txt", "".join(_stem(data.filenames[i.id]) + "\n" for i in data.images))


IMAGE_DIR = {
    ExportFormat.coco: "images",
    ExportFormat.yolo_det: "images/train",
    ExportFormat.yolo_seg: "images/train",
    ExportFormat.voc: "JPEGImages",
}


def write_export(data: ExportData, fmt: ExportFormat, out: BinaryIO, only_done: bool, include_images: bool) -> None:
    """Write the complete dataset zip to `out` (a file opened for binary writing)."""
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", _readme(data, fmt, only_done, include_images))
        z.writestr("classes.txt", "".join(l.name + "\n" for l in data.labels))
        if fmt == ExportFormat.coco:
            _write_coco(z, data)
        elif fmt == ExportFormat.voc:
            _write_voc(z, data)
        else:
            _write_yolo(z, data, segmentation=fmt == ExportFormat.yolo_seg)

        if include_images:
            for img in data.images:
                path = storage.working_path(img)
                if path.exists():
                    # Images are already compressed; storing them is faster and no bigger.
                    z.write(path, f"{IMAGE_DIR[fmt]}/{data.filenames[img.id]}", compress_type=zipfile.ZIP_STORED)
