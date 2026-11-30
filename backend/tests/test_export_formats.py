"""Unit tests for the export coordinate conversions (COCO / YOLO / VOC)."""

import pytest

from app.services.export_formats import (
    box_as_polygon,
    coco_bbox,
    coco_segmentation,
    from_voc_bbox,
    from_yolo_bbox,
    voc_bbox,
    yolo_bbox,
    yolo_line,
    yolo_polygon,
)

W, H = 640, 480


# ---------- COCO: [x, y, w, h], absolute pixels ----------

def test_coco_bbox_is_top_left_plus_size() -> None:
    assert coco_bbox(10, 20, 30, 40) == [10, 20, 30, 40]
    assert coco_bbox(1.234, 5.678, 9.999, 0.001) == [1.23, 5.68, 10.0, 0.0]


def test_coco_segmentation_is_flat_list_of_polygons() -> None:
    assert coco_segmentation([[1, 2], [3, 4], [5, 6]]) == [[1, 2, 3, 4, 5, 6]]


def test_box_as_polygon_corners_clockwise() -> None:
    assert box_as_polygon(10, 20, 30, 40) == [[10, 20], [40, 20], [40, 60], [10, 60]]


# ---------- YOLO: centre + size, normalised ----------

def test_yolo_full_image_box() -> None:
    assert yolo_bbox(0, 0, W, H, W, H) == (0.5, 0.5, 1.0, 1.0)


def test_yolo_known_box() -> None:
    # box from (64, 48) to (192, 144): centre (128, 96), size 128 x 96
    assert yolo_bbox(64, 48, 128, 96, W, H) == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_yolo_uses_width_for_x_and_height_for_y() -> None:
    """Classic bug: dividing x by height. Non-square image catches it."""
    xc, yc, w, h = yolo_bbox(0, 0, 320, 120, W, H)
    assert (xc, yc, w, h) == pytest.approx((0.25, 0.125, 0.5, 0.25))


def test_yolo_values_clamped_to_unit_range() -> None:
    assert all(0 <= v <= 1 for v in yolo_bbox(-5, -5, W + 10, H + 10, W, H))


def test_yolo_roundtrip() -> None:
    box = (12.5, 300.25, 77.75, 40.0)
    assert from_yolo_bbox(*yolo_bbox(*box, W, H), W, H) == pytest.approx(box)


def test_yolo_polygon_normalised_xy_pairs() -> None:
    assert yolo_polygon([[0, 0], [W, 0], [W / 2, H]], W, H) == [0, 0, 1, 0, 0.5, 1]


def test_yolo_line_format() -> None:
    assert yolo_line(3, (0.5, 0.25, 0.1, 0.2)) == "3 0.500000 0.250000 0.100000 0.200000"


# ---------- VOC: 1-based inclusive integer corners ----------

def test_voc_integer_box_is_1_based_inclusive() -> None:
    # continuous [10, 20) x [5, 15)  ->  pixels 11..20, 6..15 (1-based)
    assert voc_bbox(10, 5, 10, 10, W, H) == (11, 6, 20, 15)


def test_voc_full_image() -> None:
    assert voc_bbox(0, 0, W, H, W, H) == (1, 1, W, H)


def test_voc_roundtrip_integer_boxes() -> None:
    for box in [(0, 0, 1, 1), (10, 20, 30, 40), (600, 400, 40, 80)]:
        assert from_voc_bbox(*voc_bbox(*box, W, H)) == box


def test_voc_subpixel_boxes_within_one_pixel() -> None:
    box = (10.4, 20.6, 30.3, 40.7)
    back = from_voc_bbox(*voc_bbox(*box, W, H))
    assert all(abs(a - b) <= 1 for a, b in zip(back, box))


def test_voc_never_empty_and_inside_image() -> None:
    xmin, ymin, xmax, ymax = voc_bbox(639.9, 479.9, 0.05, 0.05, W, H)
    assert 1 <= xmin <= xmax <= W and 1 <= ymin <= ymax <= H
