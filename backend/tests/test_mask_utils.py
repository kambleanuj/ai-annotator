"""Mask -> polygon conversion (continuous pixel coordinates)."""

import cv2
import numpy as np

from app.services.geometry import polygon_area
from app.services.mask_utils import mask_to_shape


def test_empty_mask() -> None:
    assert mask_to_shape(np.zeros((20, 20), bool)) is None


def rasterize(polygon, shape) -> np.ndarray:
    """Pixel (i, j) is inside if its centre (i + 0.5, j + 0.5) is inside the polygon.

    (cv2.fillPoly would also paint pixels a zero-width bridge merely touches.)"""
    from matplotlib.path import Path

    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    centres = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], axis=1)
    return Path(np.array(polygon)).contains_points(centres).reshape(h, w)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def test_square_boundary_is_on_pixel_edges() -> None:
    m = np.zeros((40, 40), bool)
    m[10:20, 5:25] = True  # pixels x 5..24, y 10..19 -> continuous box (5,10)-(25,20)
    s = mask_to_shape(m, epsilon_px=1.0)
    assert s.bbox == (5, 10, 20, 10) and s.area == 200 and s.parts == 1
    xs = [p[0] for p in s.polygon]
    ys = [p[1] for p in s.polygon]
    # within 0.125 px (upscale factor 4) of the true pixel edges
    assert abs(min(xs) - 5) <= 0.13 and abs(max(xs) - 25) <= 0.13
    assert abs(min(ys) - 10) <= 0.13 and abs(max(ys) - 20) <= 0.13
    assert len(s.polygon) == 4  # a rectangle simplifies to 4 corners
    assert abs(polygon_area(s.polygon) - 200) / 200 < 0.04


def test_circle_area_close_and_simplified() -> None:
    m = np.zeros((300, 300), np.uint8)
    cv2.circle(m, (150, 150), 100, 1, -1)
    s = mask_to_shape(m.astype(bool))
    assert abs(polygon_area(s.polygon) - m.sum()) / m.sum() < 0.01
    assert 12 <= len(s.polygon) <= 120  # simplified, but still round


def test_small_specks_are_dropped() -> None:
    m = np.zeros((50, 50), bool)
    m[2:5, 2:5] = True  # 9 px speck (< 5 % of the large part)
    m[20:40, 20:45] = True  # 500 px object
    s = mask_to_shape(m)
    assert s.parts == 1 and s.bbox == (20, 20, 25, 20) and s.area == 500


def test_large_parts_are_joined_into_one_polygon() -> None:
    """Regression: an object split in two must not lose half its area (seen on a real photo: IoU 0.52)."""
    m = np.zeros((100, 120), bool)
    m[10:50, 10:50] = True  # 1600 px
    m[60:90, 70:110] = True  # 1200 px
    s = mask_to_shape(m)
    assert s.parts == 2 and s.area == 2800 and s.bbox == (10, 10, 100, 80)
    assert iou(rasterize(s.polygon, m.shape), m) > 0.99
    assert abs(polygon_area(s.polygon) - 2800) / 2800 < 0.03  # bridges add no area


def test_automatic_tolerance_simplifies_large_objects() -> None:
    m = np.zeros((900, 900), np.uint8)
    cv2.circle(m, (450, 450), 400, 1, -1)
    fine = mask_to_shape(m.astype(bool), epsilon_px=1.0)
    auto = mask_to_shape(m.astype(bool))
    assert len(auto.polygon) < len(fine.polygon) / 2
    assert iou(rasterize(auto.polygon, m.shape), m.astype(bool)) > 0.99


def test_thin_line_falls_back_to_box() -> None:
    m = np.zeros((10, 10), bool)
    m[5, 2:8] = True
    s = mask_to_shape(m)
    assert len(s.polygon) >= 3 and s.bbox == (2, 5, 6, 1)


def test_polygon_stays_inside_image() -> None:
    m = np.ones((30, 40), bool)
    s = mask_to_shape(m)
    assert all(0 <= x <= 40 and 0 <= y <= 30 for x, y in s.polygon)
