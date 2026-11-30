"""Coordinate conversions from our internal convention to export formats.

Internal convention (see docs/ARCHITECTURE.md): working-image pixels, origin
at the top-left corner, x right, y down, floats. A box is (x, y, w, h) with
(x, y) its top-left corner. A polygon is [[x, y], ...].

Every format-specific coordinate rule lives in this one module, so it can be
unit-tested in isolation and the exporters only assemble files.

| Format     | Box                                   | Units                       |
|------------|---------------------------------------|-----------------------------|
| COCO       | [x, y, w, h]  (top-left + size)        | absolute pixels, float      |
| YOLO       | xc yc w h     (centre + size)          | normalised to 0..1 by W, H  |
| Pascal VOC | xmin ymin xmax ymax (inclusive corners)| integer pixels, 1-based     |
"""

import math

Box = tuple[float, float, float, float]  # x, y, w, h
Polygon = list[list[float]]


def _clamp01(v: float) -> float:
    return min(max(v, 0.0), 1.0)


# ---------------- COCO ----------------

def coco_bbox(x: float, y: float, w: float, h: float) -> list[float]:
    """COCO uses exactly our convention: [x_min, y_min, width, height] in pixels."""
    return [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]


def coco_segmentation(points: Polygon) -> list[list[float]]:
    """COCO polygon: a list of polygons, each a flat [x1, y1, x2, y2, ...] list."""
    return [[round(c, 2) for pt in points for c in pt]]


def box_as_polygon(x: float, y: float, w: float, h: float) -> Polygon:
    """The 4 corners of a box, clockwise from top-left.

    Used where a format needs a polygon but the annotation is a box (COCO
    `segmentation`, YOLO-seg), so every annotation is exported, not dropped.
    """
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


# ---------------- YOLO ----------------

def yolo_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """YOLO detection: (x_center, y_center, width, height), each divided by the image size."""
    return (
        _clamp01((x + w / 2) / img_w),
        _clamp01((y + h / 2) / img_h),
        _clamp01(w / img_w),
        _clamp01(h / img_h),
    )


def yolo_polygon(points: Polygon, img_w: int, img_h: int) -> list[float]:
    """YOLO segmentation: x1 y1 x2 y2 ... each divided by the image size."""
    return [v for px, py in points for v in (_clamp01(px / img_w), _clamp01(py / img_h))]


def yolo_line(class_id: int, values: list[float] | tuple[float, ...]) -> str:
    """One line of a YOLO label file (6 decimals ≈ 0.006 px on a 1000 px image)."""
    return " ".join([str(class_id), *(f"{v:.6f}" for v in values)])


# ---------------- Pascal VOC ----------------

def voc_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Pascal VOC: integer, 1-based, inclusive pixel corners (xmin, ymin, xmax, ymax).

    A box covering the continuous range [10.0, 20.0) covers 0-based pixels
    10..19, i.e. 1-based pixels 11..20 -> xmin = round(x) + 1, xmax = round(x + w).
    Results are clamped to the image (1..W, 1..H) and are never empty.
    """
    xmin = min(max(round(x) + 1, 1), img_w)
    ymin = min(max(round(y) + 1, 1), img_h)
    xmax = min(max(round(x + w), xmin), img_w)
    ymax = min(max(round(y + h), ymin), img_h)
    return xmin, ymin, xmax, ymax


# ---------------- inverse conversions (used by tests and, later, import) ----------------

def from_yolo_bbox(xc: float, yc: float, w: float, h: float, img_w: int, img_h: int) -> Box:
    return ((xc - w / 2) * img_w, (yc - h / 2) * img_h, w * img_w, h * img_h)


def from_voc_bbox(xmin: int, ymin: int, xmax: int, ymax: int) -> Box:
    return (xmin - 1, ymin - 1, xmax - xmin + 1, ymax - ymin + 1)


def is_finite_box(b: Box) -> bool:
    return all(math.isfinite(v) for v in b)
