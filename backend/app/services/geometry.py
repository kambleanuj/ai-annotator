"""Geometry helpers for annotations, in working-image pixel coordinates
(origin top-left, x right, y down).

The server is the final authority on geometry: it recomputes bounding boxes
and areas from what the client sends and rejects shapes that are not finite or
lie outside the image, so bad data can never reach the database or an export.
"""

import math
from dataclasses import dataclass

# Clients may send coordinates a hair outside the image because of float
# rounding at the edges; anything within this tolerance is clamped instead of
# rejected.
EDGE_TOLERANCE_PX = 0.5
# Stored coordinates are rounded to 1/100 px: far below annotation accuracy,
# but keeps the JSON small and comparisons stable.
DECIMALS = 2
# Smallest shape we accept: both sides of the bounding box must be at least
# this many pixels. Smaller shapes are almost always accidental clicks / tiny
# drags, and they also break training (YOLO / COCO tools drop or choke on them).
MIN_SIZE_PX = 4.0


class GeometryError(ValueError):
    """Invalid shape. The message is shown to the user."""


@dataclass(frozen=True)
class Geometry:
    x: float
    y: float
    w: float
    h: float
    points: list[list[float]] | None
    area: float


def polygon_area(points: list[list[float]]) -> float:
    """Area of a simple polygon via the shoelace formula (always >= 0)."""
    s = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def polygon_bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    """(x, y, w, h) of the smallest axis-aligned box containing all points."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _clamp_coord(v: float, limit: float, what: str) -> float:
    if not math.isfinite(v):
        raise GeometryError(f"{what} is not a finite number.")
    if v < -EDGE_TOLERANCE_PX or v > limit + EDGE_TOLERANCE_PX:
        raise GeometryError(f"{what} = {v:.1f} lies outside the image (0..{limit}).")
    return round(min(max(v, 0.0), limit), DECIMALS)


def normalize_bbox(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> Geometry:
    """Validate a box and clamp it into the image."""
    x1 = _clamp_coord(x, img_w, "Box x")
    y1 = _clamp_coord(y, img_h, "Box y")
    x2 = _clamp_coord(x + w, img_w, "Box right edge")
    y2 = _clamp_coord(y + h, img_h, "Box bottom edge")
    bw, bh = round(x2 - x1, DECIMALS), round(y2 - y1, DECIMALS)
    if bw <= 0 or bh <= 0:
        raise GeometryError("Box has zero width or height.")
    return Geometry(x=x1, y=y1, w=bw, h=bh, points=None, area=round(bw * bh, DECIMALS))


def normalize_polygon(points: list[list[float]], img_w: int, img_h: int) -> Geometry:
    """Validate a polygon, clamp it into the image, derive its box and area."""
    if len(points) < 3:
        raise GeometryError("A polygon needs at least 3 points.")
    clean: list[list[float]] = []
    for i, p in enumerate(points):
        if len(p) != 2:
            raise GeometryError(f"Point {i} must be [x, y].")
        pt = [_clamp_coord(p[0], img_w, f"Point {i} x"), _clamp_coord(p[1], img_h, f"Point {i} y")]
        if not clean or pt != clean[-1]:  # drop consecutive duplicates
            clean.append(pt)
    if len(clean) > 1 and clean[0] == clean[-1]:  # closing point repeated
        clean.pop()
    if len(clean) < 3:
        raise GeometryError("A polygon needs at least 3 distinct points.")
    area = polygon_area(clean)
    if area <= 0:
        raise GeometryError("Polygon has zero area (all points on a line).")
    x, y, w, h = polygon_bbox(clean)
    return Geometry(
        x=x, y=y, w=round(w, DECIMALS), h=round(h, DECIMALS), points=clean, area=round(area, DECIMALS)
    )


def check_min_size(geom: Geometry) -> None:
    """Reject shapes smaller than MIN_SIZE_PX (bounding box) and polygon slivers.

    Kept separate from normalize_*: the save endpoint only applies it to new or
    changed shapes, so annotations stored before this rule existed can still be
    saved unchanged.
    """
    if geom.w < MIN_SIZE_PX or geom.h < MIN_SIZE_PX:
        kind = "Polygon" if geom.points else "Box"
        raise GeometryError(
            f"{kind} is only {geom.w:g} × {geom.h:g} px; the minimum is {MIN_SIZE_PX:g} × {MIN_SIZE_PX:g} px."
        )
    if geom.points and geom.area < MIN_SIZE_PX:
        raise GeometryError(f"Polygon is a thin sliver (area {geom.area:g} px²); it encloses almost nothing.")
