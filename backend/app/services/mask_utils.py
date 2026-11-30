"""Turn a binary mask (from SAM) into an editable polygon and a box.

Coordinates follow the project convention: continuous pixel coordinates where
pixel (i, j) covers [i, i+1) x [j, j+1). OpenCV contours run through pixel
*centres*, which would shrink every polygon by half a pixel. To keep the
boundary accurate, the object's crop is upscaled by `k` (nearest neighbour)
before tracing; that reduces the error to 0.5/k px (0.125 px for k = 4).

Choices measured on real SAM masks (docs/DECISIONS.md, "Mask to polygon"):
- Simplification tolerance = 0.4 % of the object's size (min 1 px): 2–4x fewer
  vertices (easier to edit) for <= 0.6 % IoU loss against the mask.
- A mask can come in several parts (an object split by an occluder). Specks
  < 5 % of the largest part are dropped; the remaining parts are joined into
  ONE polygon by zero-width "bridges" (same idea as Ultralytics'
  merge_multi_segment), because annotations are single polygons and YOLO-seg
  has no multi-polygon. The bridges add no area, so the polygon still
  rasterises to the mask. Keeping only the largest part instead dropped one
  real example to IoU 0.52.
"""

from dataclasses import dataclass

import cv2
import numpy as np

RELATIVE_TOLERANCE = 0.004  # of the object's bounding-box diagonal
MIN_PART_FRACTION = 0.05  # parts smaller than this fraction of the largest are noise


@dataclass
class MaskShape:
    polygon: list[list[float]]  # outline (parts joined by bridges), simplified
    bbox: tuple[float, float, float, float]  # x, y, w, h: tight box of the kept parts
    area: float  # pixel count of the kept parts
    parts: int  # number of kept parts joined into the polygon


def _upscale_factor(crop_pixels: int) -> int:
    # Keep the upscaled crop small enough to stay fast on big objects.
    if crop_pixels <= 1_000_000:
        return 4
    if crop_pixels <= 4_000_000:
        return 2
    return 1


def _trace(component: np.ndarray, x: int, y: int, epsilon_px: float) -> np.ndarray:
    """Simplified outer boundary of one component (cropped at x, y), in image coordinates."""
    h, w = component.shape
    k = _upscale_factor(w * h)
    up = cv2.resize(component, (w * k, h * k), interpolation=cv2.INTER_NEAREST) if k > 1 else component
    up = cv2.copyMakeBorder(up, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # contour can't touch the edge
    contours, _ = cv2.findContours(up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(contour, epsilon_px * k, True)[:, 0, :].astype(np.float64)
    # undo border, pixel centre -> continuous coords, undo scale, add crop offset
    pts = (approx - 1 + 0.5) / k + np.array([x, y])
    if len(pts) < 3:  # degenerate (e.g. a 1-pixel line): use the component's box
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)
    return pts


def bridge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Join polygon b into polygon a through their closest pair of vertices.

    Result: a[0..i], b[j..end], b[0..j], a[i..end]. The two bridge edges run
    along the same segment in opposite directions, so they add no area.
    """
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return np.concatenate([a[: i + 1], b[j:], b[: j + 1], a[i:]])


def mask_to_shape(mask: np.ndarray, epsilon_px: float | None = None) -> MaskShape | None:
    """Polygon for a mask. `epsilon_px` overrides the automatic simplification tolerance.

    Returns None for an empty mask.
    """
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas)
    keep = [int(c) + 1 for c in order if areas[c] >= MIN_PART_FRACTION * areas[order[0]]]

    # Tight box of all kept parts.
    x1 = min(stats[c, cv2.CC_STAT_LEFT] for c in keep)
    y1 = min(stats[c, cv2.CC_STAT_TOP] for c in keep)
    x2 = max(stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] for c in keep)
    y2 = max(stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] for c in keep)
    eps = epsilon_px if epsilon_px is not None else max(1.0, RELATIVE_TOLERANCE * float(np.hypot(x2 - x1, y2 - y1)))

    polygon = None
    for c in keep:  # largest first
        x, y, w, h = (int(v) for v in stats[c, :4])
        comp = (labels[y:y + h, x:x + w] == c).astype(np.uint8)
        pts = _trace(comp, x, y, eps)
        polygon = pts if polygon is None else bridge(polygon, pts)

    return MaskShape(
        polygon=[[round(float(px), 2), round(float(py), 2)] for px, py in polygon],
        bbox=(float(x1), float(y1), float(x2 - x1), float(y2 - y1)),
        area=float(sum(int(areas[c - 1]) for c in keep)),
        parts=len(keep),
    )
