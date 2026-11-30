"""Server-side geometry validation (working-image pixel coordinates)."""

import math

import pytest

from app.services.geometry import (
    MIN_SIZE_PX,
    GeometryError,
    check_min_size,
    normalize_bbox,
    normalize_polygon,
    polygon_area,
    polygon_bbox,
)

W, H = 100, 50


def test_polygon_area_and_bbox() -> None:
    square = [[10, 10], [20, 10], [20, 20], [10, 20]]
    assert polygon_area(square) == 100
    assert polygon_area(square[::-1]) == 100  # orientation doesn't matter
    assert polygon_bbox(square) == (10, 10, 10, 10)
    triangle = [[0, 0], [4, 0], [0, 3]]
    assert polygon_area(triangle) == 6


def test_bbox_inside_image_kept() -> None:
    g = normalize_bbox(10, 5, 30, 20, W, H)
    assert (g.x, g.y, g.w, g.h, g.area) == (10, 5, 30, 20, 600)
    assert g.points is None


def test_bbox_touching_edges_is_valid() -> None:
    g = normalize_bbox(0, 0, W, H, W, H)
    assert (g.x, g.y, g.w, g.h) == (0, 0, W, H)


def test_bbox_within_tolerance_is_clamped() -> None:
    g = normalize_bbox(-0.3, 0, W + 0.6, H, W, H)  # right edge at 100.3
    assert (g.x, g.w) == (0, W)


@pytest.mark.parametrize(
    "box",
    [(-5, 0, 10, 10), (95, 0, 10, 10), (0, 45, 10, 10), (10, 10, 0, 5), (10, 10, 5, -1), (math.nan, 0, 1, 1)],
)
def test_bad_boxes_rejected(box: tuple) -> None:
    with pytest.raises(GeometryError):
        normalize_bbox(*box, W, H)


def test_polygon_normalized() -> None:
    g = normalize_polygon([[10, 10], [30, 10], [30, 10], [20, 40], [10, 10]], W, H)
    # consecutive duplicate and repeated closing point removed
    assert g.points == [[10, 10], [30, 10], [20, 40]]
    assert (g.x, g.y, g.w, g.h) == (10, 10, 20, 30)
    assert g.area == 300


def test_polygon_rounding() -> None:
    g = normalize_polygon([[1.23456, 1], [9.87654, 1], [5, 8]], W, H)
    assert g.points[0] == [1.23, 1] and g.points[1] == [9.88, 1]


@pytest.mark.parametrize(
    "pts",
    [
        [[0, 0], [10, 0]],  # too few
        [[0, 0], [10, 10], [20, 20]],  # collinear => zero area
        [[0, 0], [200, 0], [0, 10]],  # outside
        [[0, 0], [10, 0], [math.inf, 5]],
        [[1, 1], [1, 1], [1, 1], [1, 1]],
    ],
)
def test_bad_polygons_rejected(pts: list) -> None:
    with pytest.raises(GeometryError):
        normalize_polygon(pts, W, H)


@pytest.mark.parametrize(
    ("box", "ok"),
    [((0, 0, 4, 4), True), ((0, 0, 3.99, 50), False), ((0, 0, 50, 3), False), ((10, 10, 4, 40), True)],
)
def test_min_size_for_boxes(box: tuple, ok: bool) -> None:
    geom = normalize_bbox(*box, W, H)
    if ok:
        check_min_size(geom)
    else:
        with pytest.raises(GeometryError, match="minimum is 4"):
            check_min_size(geom)


def test_min_size_for_polygons() -> None:
    assert MIN_SIZE_PX == 4
    check_min_size(normalize_polygon([[0, 0], [4, 0], [4, 4]], W, H))  # 4 x 4 box, area 8
    with pytest.raises(GeometryError, match="minimum"):
        check_min_size(normalize_polygon([[0, 0], [3, 0], [3, 30]], W, H))  # only 3 px wide
    with pytest.raises(GeometryError, match="sliver"):
        # 40 x 4 bounding box but almost no area: a needle
        check_min_size(normalize_polygon([[0, 0], [40, 4], [40, 4.1]], W, H))
