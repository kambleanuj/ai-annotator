"""Synthetic rendering glitches pasted onto real game screenshots.

Each glitch is drawn from a mask we create ourselves, so the ground truth is
exact (no human labelling error). Four common, visually distinct types:

  missing texture     magenta/black checkerboard: the engine's "texture not found"
  stretched polygon   a long spike smeared from nearby pixels: a vertex flying off
  corrupted pixels    a block of random-coloured 8x8 tiles: broken video memory
  flickering stripes  alternating bands of two colours: z-fighting

Everything is deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GLITCH_TYPES = ("missing texture", "stretched polygon", "corrupted pixels", "flickering stripes")
MIN_SIDE = 32  # px: every glitch is at least this big in both directions


@dataclass
class Glitch:
    kind: str
    mask: np.ndarray  # bool, image size


def _blob(rng: np.random.Generator, cx: float, cy: float, r: float, h: int, w: int) -> np.ndarray:
    """Irregular convex-ish polygon (5-9 vertices) around (cx, cy)."""
    n = int(rng.integers(5, 10))
    angles = np.sort(rng.uniform(0, 2 * np.pi, n))
    radii = r * rng.uniform(0.6, 1.0, n)
    pts = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def _missing_texture(img, rng, h, w):
    r = rng.uniform(0.06, 0.14) * min(h, w)
    cx, cy = rng.uniform(r, w - r), rng.uniform(r, h - r)
    mask = _blob(rng, cx, cy, r, h, w)
    cell = int(rng.integers(8, 17))
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // cell + yy // cell) % 2).astype(bool)
    tex = np.where(checker[..., None], np.array([255, 0, 255], np.uint8), np.array([0, 0, 0], np.uint8))
    img[mask] = tex[mask]
    return mask


def _stretched_polygon(img, rng, h, w):
    # A thin triangle from a base near some point to a far-away tip.
    length = rng.uniform(0.25, 0.5) * w
    base = rng.uniform(0.04, 0.09) * min(h, w)
    ang = rng.uniform(0, 2 * np.pi)
    bx, by = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
    tx, ty = np.clip(bx + length * np.cos(ang), 0, w - 1), np.clip(by + length * np.sin(ang), 0, h - 1)
    nx, ny = -np.sin(ang) * base / 2, np.cos(ang) * base / 2
    tri = np.array([[bx + nx, by + ny], [bx - nx, by - ny], [tx, ty]])
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(tri).astype(np.int32)], 1)
    mask = mask.astype(bool)
    # Fill with a strip of pixels from around the base, stretched along the spike.
    x0, y0 = int(np.clip(bx - base, 0, w - 2)), int(np.clip(by - base, 0, h - 2))
    patch = img[y0:y0 + max(2, int(base)), x0:x0 + max(2, int(base))].copy()
    ys, xs = np.nonzero(mask)
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    stretched = cv2.resize(patch, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    stretched = np.clip(stretched.astype(np.int16) + 40, 0, 255).astype(np.uint8)  # a bit brighter: visible
    sub = mask[y1:y2, x1:x2]
    img[y1:y2, x1:x2][sub] = stretched[sub]
    return mask


def _corrupted_pixels(img, rng, h, w):
    bw = int(rng.uniform(0.08, 0.2) * w) // 8 * 8 + 8
    bh = int(rng.uniform(0.06, 0.15) * h) // 8 * 8 + 8
    x, y = int(rng.integers(0, max(1, w - bw))), int(rng.integers(0, max(1, h - bh)))
    tiles = rng.integers(0, 256, (bh // 8, bw // 8, 3), dtype=np.uint8)
    block = cv2.resize(tiles, (bw, bh), interpolation=cv2.INTER_NEAREST)
    region = img[y:y + bh, x:x + bw]
    block = block[: region.shape[0], : region.shape[1]]
    region[:] = block
    mask = np.zeros((h, w), bool)
    mask[y:y + block.shape[0], x:x + block.shape[1]] = True
    return mask


def _flickering_stripes(img, rng, h, w):
    r = rng.uniform(0.07, 0.15) * min(h, w)
    cx, cy = rng.uniform(r, w - r), rng.uniform(r, h - r)
    mask = _blob(rng, cx, cy, r, h, w)
    period = int(rng.integers(6, 13))
    ang = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w]
    bands = (((xx * np.cos(ang) + yy * np.sin(ang)) // period) % 2).astype(bool)
    color = rng.integers(0, 256, 3).astype(np.uint8)
    inv = 255 - img
    stripes = np.where(bands[..., None], color, inv)
    img[mask] = stripes[mask]
    return mask


_DRAW = {
    "missing texture": _missing_texture,
    "stretched polygon": _stretched_polygon,
    "corrupted pixels": _corrupted_pixels,
    "flickering stripes": _flickering_stripes,
}


def _big_enough(mask: np.ndarray) -> bool:
    ys, xs = np.nonzero(mask)
    return len(xs) > 0 and xs.max() - xs.min() + 1 >= MIN_SIDE and ys.max() - ys.min() + 1 >= MIN_SIDE


def add_glitches(img: np.ndarray, seed: int, count: int | None = None) -> tuple[np.ndarray, list[Glitch]]:
    """Paste 1-3 non-overlapping glitches onto a copy of `img` (RGB uint8).

    Returns the new image and the glitches with their exact masks.
    """
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = out.shape[:2]
    n = count if count is not None else int(rng.integers(1, 4))
    taken = np.zeros((h, w), bool)
    glitches: list[Glitch] = []
    for _ in range(n * 10):  # a few attempts per glitch to avoid overlaps
        if len(glitches) == n:
            break
        kind = GLITCH_TYPES[int(rng.integers(len(GLITCH_TYPES)))]
        trial = out.copy()
        mask = _DRAW[kind](trial, rng, h, w)
        # Keep a 4 px gap between glitches so every one is a separate object.
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if not _big_enough(mask) or (grown & taken).any():
            continue
        out = trial
        taken |= mask
        glitches.append(Glitch(kind, mask))
    return out, glitches
