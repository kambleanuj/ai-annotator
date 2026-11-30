/**
 * Annotation quality checks (pure functions, unit-tested in quality.test.ts).
 *
 *  - Minimum size: the same rule the server enforces (backend
 *    app/services/geometry.py, MIN_SIZE_PX). Checking it here too gives an
 *    instant, friendly message instead of a failed autosave.
 *  - Duplicate warning: a NEW annotation that overlaps an existing one of the
 *    same label with IoU > 0.5 is probably the same object drawn twice.
 *  - Box → outline guard (`outlineFromBox`).
 */
import { withPoints, type Annotation } from "./annotations";
import { polygonArea, type Polygon, type Rect } from "./geometry";
import { boxIoU } from "./suggestions";

export const MIN_SIZE_PX = 4;
export const DUPLICATE_IOU = 0.5;

const fmt = (v: number) => String(Math.round(v * 100) / 100);

/** Why this shape is too small to keep, or null if it is fine. */
export function sizeProblem(a: Pick<Annotation, "type" | "w" | "h" | "points">): string | null {
  const kind = a.type === "bbox" ? "Box" : "Polygon";
  if (a.w < MIN_SIZE_PX || a.h < MIN_SIZE_PX)
    return `${kind} is only ${fmt(a.w)} × ${fmt(a.h)} px; the minimum is ${MIN_SIZE_PX} × ${MIN_SIZE_PX} px.`;
  if (a.type === "polygon" && a.points && polygonArea(a.points) < MIN_SIZE_PX)
    return "Polygon is a thin sliver; it encloses almost no area.";
  return null;
}

/** Ray casting: is (x, y) inside the polygon? */
export function pointInPolygon(x: number, y: number, poly: Polygon): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function shapeArea(a: Annotation): number {
  return a.type === "polygon" && a.points ? polygonArea(a.points) : a.w * a.h;
}

function contains(a: Annotation, x: number, y: number): boolean {
  if (a.type === "polygon" && a.points) return pointInPolygon(x, y, a.points);
  return x >= a.x && x <= a.x + a.w && y >= a.y && y <= a.y + a.h;
}

/**
 * IoU of the two SHAPES (not just their boxes): exact for two boxes; for
 * polygons the intersection area is estimated by sampling a grid of points
 * over the overlap of the two bounding boxes (`grid` × `grid` cell centres;
 * 64 × 64 keeps the error well below 1 %, which is plenty for a 0.5 threshold).
 */
export function shapeIoU(a: Annotation, b: Annotation, grid = 64): number {
  if (a.type === "bbox" && b.type === "bbox") return boxIoU(a, b);
  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(a.x + a.w, b.x + b.w);
  const iy2 = Math.min(a.y + a.h, b.y + b.h);
  if (ix2 <= ix1 || iy2 <= iy1) return 0;
  const cw = (ix2 - ix1) / grid;
  const ch = (iy2 - iy1) / grid;
  let hits = 0;
  for (let i = 0; i < grid; i++) {
    const y = iy1 + (i + 0.5) * ch;
    for (let j = 0; j < grid; j++) {
      const x = ix1 + (j + 0.5) * cw;
      if (contains(a, x, y) && contains(b, x, y)) hits++;
    }
  }
  const inter = hits * cw * ch;
  const union = shapeArea(a) + shapeArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

export type DuplicatePair = { newId: string; otherId: string; iou: number };

/**
 * For each newly created annotation, the existing annotation (same label) it
 * overlaps most, if that IoU is above `threshold`. New annotations are also
 * compared with each other (e.g. "Accept all" with two overlapping detections).
 */
export function findDuplicates(created: Annotation[], all: Annotation[], threshold = DUPLICATE_IOU): DuplicatePair[] {
  const out: DuplicatePair[] = [];
  const newIds = new Set(created.map((a) => a.id));
  for (const n of created) {
    let best: DuplicatePair | null = null;
    for (const o of all) {
      if (o.id === n.id || o.label_id !== n.label_id) continue;
      // A pair of new annotations is reported once (on the later one).
      if (newIds.has(o.id) && created.indexOf(o) > created.indexOf(n)) continue;
      if (boxIoU(n as Rect, o as Rect) === 0) continue; // cheap reject before sampling
      const iou = shapeIoU(n, o);
      if (iou > threshold && (!best || iou > best.iou)) best = { newId: n.id, otherId: o.id, iou };
    }
    if (best) out.push(best);
  }
  return out;
}

/**
 * Box → outline: SAM's outline for a box replaces the box only if it really
 * fills that box. Its tight bounding box must match the original box with IoU
 * >= OUTLINE_MIN_IOU; otherwise SAM probably picked a part (a shirt instead of
 * the person) or something else, and the box is kept.
 */
export const OUTLINE_MIN_IOU = 0.6;

export function outlineFromBox(box: Annotation, points: Polygon, minIoU = OUTLINE_MIN_IOU): Annotation | null {
  if (box.type !== "bbox" || points.length < 3) return null;
  const outline = withPoints({ ...box, type: "polygon" }, points);
  if (sizeProblem(outline) || boxIoU(box, outline) < minIoU) return null;
  // A user-drawn box outlined by SAM becomes an AI annotation the user accepted;
  // an AI box keeps its source and status (outlining is not a human edit).
  return box.source === "manual"
    ? { ...outline, source: "sam", ai_status: "accepted_unchanged", confidence: null }
    : outline;
}
