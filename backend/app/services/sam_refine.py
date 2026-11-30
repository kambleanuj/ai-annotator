"""Make SAM's multi-click refinement stable (pure functions, unit-tested).

Background (docs/DECISIONS.md, "Phase 9b"): SAM was trained in rounds where
each round gets the clicks so far AND the previous round's low-resolution mask
logits as an extra prompt, with at most ~9 clicks. Sending 15-20 clicks without
that "memory" is outside its training, and our evaluation showed SAM 2.1-tiny's
IoU dropping after ~12 clicks. The service therefore:

1. feeds the previous logits back as `mask_input` (single-mask output then);
2. sends only the last MAX_FEEDBACK_POINTS clicks while the mask carries the state;
3. checks the result against ALL clicks and falls back to a plain decode when
   the new mask contradicts them or collapses (`violations`, `low_res_iou`);
4. for a single click, prefers the larger of near-equally-scored candidate
   masks (the whole object rather than a part: `pick_mask`);
5. cleans the final mask (`clean_mask`): drops parts that only contain
   negative clicks, fills small holes that no negative click asks for.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_FEEDBACK_POINTS = 8  # SAM saw up to ~9 points during training
TIE_MARGIN = 0.05  # scores closer than this count as a tie (first click)
COLLAPSE_IOU = 0.5  # a correction should not change the mask more than this
HOLE_FRACTION = 0.01  # fill holes smaller than 1 % of the mask area (min 16 px)


def pick_mask(scores: np.ndarray, areas: np.ndarray) -> int:
    """Index of the mask to use: the highest score, but among masks scoring
    within TIE_MARGIN of the best, the largest one (SAM 2 tends to return an
    object PART first; users clicking an object usually mean all of it)."""
    best = float(scores.max())
    near = np.flatnonzero(scores >= best - TIE_MARGIN)
    return int(near[np.argmax(areas[near])])


def violations(mask: np.ndarray, points: list[list[float]], labels: list[int]) -> int:
    """How many clicks the mask contradicts: positive clicks outside it plus
    negative clicks inside it (points in image pixels)."""
    h, w = mask.shape
    bad = 0
    for (x, y), lab in zip(points, labels):
        r, c = min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)
        if bool(mask[r, c]) != bool(lab):
            bad += 1
    return bad


def low_res_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two logit maps thresholded at 0."""
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def clean_mask(mask: np.ndarray, points: list[list[float]], labels: list[int]) -> np.ndarray:
    """Remove parts that only negative clicks touch and fill small holes.

    Parts without any click are kept (an object split by an occluder is still
    one object); mask_to_shape already drops tiny specks."""
    m = mask.astype(np.uint8)
    if not m.any():
        return mask
    h, w = m.shape

    def at(x: float, y: float) -> tuple[int, int]:
        return min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)

    n, comp = cv2.connectedComponents(m, connectivity=8)
    pos = {comp[at(x, y)] for (x, y), lab in zip(points, labels) if lab == 1}
    neg = {comp[at(x, y)] for (x, y), lab in zip(points, labels) if lab == 0}
    for c in (neg - pos) - {0}:
        m[comp == c] = 0

    # Holes = background regions not connected to the image border.
    inv = (1 - m).astype(np.uint8)
    n_bg, bg = cv2.connectedComponents(inv, connectivity=4)
    border = set(np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]])))
    neg_bg = {bg[at(x, y)] for (x, y), lab in zip(points, labels) if lab == 0}
    limit = max(16, HOLE_FRACTION * int(m.sum()))
    for c in range(1, n_bg):
        if c in border or c in neg_bg:
            continue
        hole = bg == c
        if hole.sum() <= limit:
            m[hole] = 1
    return m.astype(bool)
