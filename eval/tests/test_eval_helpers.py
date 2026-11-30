"""Unit tests for the evaluation helpers (no models, no downloads).

    docker compose run --rm backend python -m pytest eval/tests -q
"""

import math

import cv2
import numpy as np
import pytest

from app.services.mask_utils import mask_to_shape
from eval.common import box_to_mask, iou, polygon_to_mask
from eval.detector_eval import match_at
from eval.glitches import GLITCH_TYPES, MIN_SIDE, add_glitches
from eval.sam_eval import manual_polygon_clicks, next_click, noc
from eval.stats import mann_whitney_u


def square(h=100, w=100, x=20, y=30, s=40) -> np.ndarray:
    m = np.zeros((h, w), bool)
    m[y:y + s, x:x + s] = True
    return m


# ---------- masks ----------

def test_box_to_mask_covers_exactly_the_box_pixels() -> None:
    m = box_to_mask(10, 20, 30, 15, 100, 100)
    assert m.sum() == 30 * 15
    assert m[20, 10] and m[34, 39] and not m[35, 40] and not m[19, 10]


def test_polygon_round_trip_with_the_apps_mask_to_shape() -> None:
    """mask -> app polygon -> raster must give the same mask back (IoU ~ 1)."""
    m = np.zeros((200, 300), np.uint8)
    cv2.circle(m, (150, 100), 60, 1, -1)
    shape = mask_to_shape(m.astype(bool))
    assert iou(polygon_to_mask(shape.polygon, 200, 300), m.astype(bool)) > 0.97


# ---------- simulated user ----------

def test_first_click_is_the_centre_and_positive() -> None:
    gt = square()
    x, y, positive = next_click(gt, np.zeros_like(gt))
    assert positive and abs(x - 40) <= 1 and abs(y - 50) <= 1


def test_click_on_over_segmentation_is_negative() -> None:
    gt = square()
    pred = gt.copy()
    pred[30:70, 60:95] = True  # 35 px too far to the right
    x, y, positive = next_click(gt, pred)
    assert not positive and 60 <= x <= 95


def test_perfect_result_needs_no_click() -> None:
    gt = square()
    assert next_click(gt, gt.copy()) is None


def test_noc() -> None:
    assert noc([0.5, 0.86, 0.9], 0.85) == 2
    assert noc([0.5] * 20, 0.85) == 20


# ---------- simulated manual polygon ----------

def test_manual_polygon_of_a_rectangle_needs_4_clicks() -> None:
    assert manual_polygon_clicks(square(), 0.9) == 4


def test_manual_polygon_of_a_circle_needs_more_clicks_for_higher_iou() -> None:
    m = np.zeros((300, 300), np.uint8)
    cv2.circle(m, (150, 150), 100, 1, -1)
    low, high = manual_polygon_clicks(m.astype(bool), 0.85), manual_polygon_clicks(m.astype(bool), 0.97)
    assert 4 <= low < high


# ---------- statistics ----------

def test_mann_whitney_exact_small_sample() -> None:
    r = mann_whitney_u([1, 2, 3], [4, 5, 6])
    assert r.method == "exact" and r.u == 0 and r.r == -1
    assert r.p == pytest.approx(0.1)  # 2 of C(6,3)=20 orderings are this extreme
    r = mann_whitney_u([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert r.p == pytest.approx(2 / 252)


def test_mann_whitney_no_difference_and_ties() -> None:
    r = mann_whitney_u([1, 2, 2, 3] * 10, [1, 2, 2, 3] * 10)
    assert r.method == "normal" and r.p == pytest.approx(1.0) and r.r == pytest.approx(0.0)
    r = mann_whitney_u(list(range(30)), [v + 15 for v in range(30)])
    assert r.p < 0.01 and r.r < 0


# ---------- glitches ----------

def test_glitches_are_deterministic_separate_and_big_enough() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    out1, g1 = add_glitches(img, seed=7, count=3)
    out2, g2 = add_glitches(img, seed=7, count=3)
    assert np.array_equal(out1, out2) and len(g1) == 3
    total = np.zeros(img.shape[:2], int)
    for g in g1:
        assert g.kind in GLITCH_TYPES
        ys, xs = np.nonzero(g.mask)
        assert np.ptp(xs) + 1 >= MIN_SIDE and np.ptp(ys) + 1 >= MIN_SIDE
        assert not np.array_equal(out1[g.mask], img[g.mask])  # pixels really changed
        total += g.mask
    assert total.max() == 1  # no overlaps
    assert np.array_equal(out1[total == 0], img[total == 0])  # nothing else touched


# ---------- detector matching ----------

def test_greedy_matching_same_class_only() -> None:
    gts = [{"category_id": 1, "bbox": [0, 0, 10, 10]}, {"category_id": 2, "bbox": [50, 50, 10, 10]}]
    dets = [{"category_id": 1, "bbox": [1, 0, 10, 10], "score": 0.9},
            {"category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.5},  # duplicate: false positive
            {"category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.8}]  # wrong class
    tp, n, missed = match_at(gts, dets)
    assert (tp, n) == (1, 3) and missed == [gts[1]]
    assert math.isclose(len(missed), 1)


def test_outline_from_coco_segmentation() -> None:
    from eval.detector_eval import outline

    assert outline({"segmentation": [[0, 0, 10, 0, 5, 8]]}) == [[0, 0], [10, 0], [5, 8]]
    assert outline({"segmentation": {"counts": "x", "size": [2, 2]}}) is None  # RLE (crowd)
    assert outline({}) is None
    two = outline({"segmentation": [[0, 0, 4, 0, 2, 3], [10, 0, 14, 0, 12, 3]]})  # two parts -> one polygon
    xs = [p[0] for p in two]
    assert min(xs) == 0 and max(xs) == 14


def test_mistake_finder_catches_all_mistakes_with_a_perfect_model() -> None:
    """Predictions = the true labels: every injected mistake must be found, and nothing else flagged."""
    import random

    from app.services.label_check import find_issues
    from eval.label_check_eval import corrupt, score

    rng = random.Random(1)
    truth = {}
    for iid in range(40):
        boxes = []
        for k in range(4):  # four separate objects in a row
            boxes.append((rng.randrange(3), (20.0 + 120 * k, 30.0 + rng.random() * 10, 60.0, 50.0)))
        truth[iid] = boxes
    broken, mistakes = corrupt(truth, 3, seed=0)
    assert len(mistakes) == 16 and {m[1] for m in mistakes} == {"missed", "wrong_label", "loose_box"}
    issues = {iid: find_issues(broken[iid], [(c, 0.9, b) for c, b in truth[iid]]) for iid in truth}
    s = score(issues, mistakes, 0.5)
    assert s["recall"] == 1.0 and s["precision"] == 1.0
