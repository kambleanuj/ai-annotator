"""Pure helpers that keep multi-click SAM refinement stable (no model needed)."""

import numpy as np

from app.services.sam_refine import clean_mask, low_res_iou, pick_mask, violations


def test_pick_mask_prefers_the_whole_object_on_near_ties() -> None:
    scores = np.array([0.90, 0.88, 0.70])
    areas = np.array([100, 400, 900])
    assert pick_mask(scores, areas) == 1  # 0.88 is within 0.05 of 0.90 and larger
    assert pick_mask(np.array([0.95, 0.80]), np.array([10, 1000])) == 0  # not a tie


def test_violations_counts_contradicted_clicks() -> None:
    m = np.zeros((50, 50), bool)
    m[10:30, 10:30] = True
    assert violations(m, [[15, 15], [40, 40]], [1, 0]) == 0
    assert violations(m, [[40, 40], [15, 15]], [1, 0]) == 2


def test_low_res_iou() -> None:
    a = np.full((4, 4), -1.0)
    a[:2] = 1.0
    assert low_res_iou(a, a) == 1.0
    b = np.full((4, 4), -1.0)
    b[2:] = 1.0
    assert low_res_iou(a, b) == 0.0


def test_clean_mask_drops_negative_only_parts_and_fills_small_holes() -> None:
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True  # object (positive click inside)
    m[30:33, 30:33] = False  # 9 px hole -> filled
    m[70:90, 70:90] = True  # separate blob the user marked as "not this"
    m[80:85, 5:10] = True  # untouched separate part -> kept
    out = clean_mask(m, [[20, 20], [80, 80]], [1, 0])
    assert out[31, 31] and not out[80, 80] and out[82, 7]


def test_clean_mask_keeps_a_hole_the_user_asked_for() -> None:
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True
    m[30:34, 30:34] = False
    out = clean_mask(m, [[20, 20], [31, 31]], [1, 0])
    assert not out[31, 31]
