/**
 * Coordinate utilities for the annotation editor.
 *
 * Two coordinate systems exist in the editor:
 *
 *   IMAGE  — pixels of the working image: origin top-left, x right, y down.
 *            Everything that is stored, sent to the API or exported uses this.
 *   SCREEN — pixels of the canvas element on screen (what the mouse reports).
 *
 * They are related by the current View (zoom + pan):
 *
 *   screen = image * scale + offset         image = (screen - offset) / scale
 *
 * The ONLY place that converts between the two is this file (screenToImage /
 * imageToScreen). The Konva canvas draws shapes inside one group whose
 * transform is exactly this View, so shapes are always kept in IMAGE
 * coordinates and are never converted by hand anywhere else.
 */

export type Point = { x: number; y: number };
export type Rect = { x: number; y: number; w: number; h: number };
export type Polygon = [number, number][];
/** Screen = image * scale + (x, y). */
export type View = { scale: number; x: number; y: number };

export const MIN_SCALE = 0.02;
export const MAX_SCALE = 40;

// ---------- screen <-> image ----------

export function screenToImage(p: Point, v: View): Point {
  return { x: (p.x - v.x) / v.scale, y: (p.y - v.y) / v.scale };
}

export function imageToScreen(p: Point, v: View): Point {
  return { x: p.x * v.scale + v.x, y: p.y * v.scale + v.y };
}

// ---------- view (zoom / pan) ----------

/** View that shows the whole image centred in the stage, with padding. */
export function fitView(imgW: number, imgH: number, stageW: number, stageH: number, padding = 20): View {
  const availW = Math.max(stageW - 2 * padding, 1);
  const availH = Math.max(stageH - 2 * padding, 1);
  const scale = clamp(Math.min(availW / imgW, availH / imgH), MIN_SCALE, MAX_SCALE);
  return { scale, x: (stageW - imgW * scale) / 2, y: (stageH - imgH * scale) / 2 };
}

/**
 * Zoom by `factor` keeping the image point under `anchor` (a screen point,
 * e.g. the mouse) fixed on screen. That's what makes wheel-zoom feel natural.
 */
export function zoomAt(v: View, anchor: Point, factor: number): View {
  const scale = clamp(v.scale * factor, MIN_SCALE, MAX_SCALE);
  const img = screenToImage(anchor, v);
  return { scale, x: anchor.x - img.x * scale, y: anchor.y - img.y * scale };
}

export function panBy(v: View, dx: number, dy: number): View {
  return { ...v, x: v.x + dx, y: v.y + dy };
}

// ---------- shapes in image coordinates ----------

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(Math.max(v, lo), hi);
}

export function clampPoint(p: Point, imgW: number, imgH: number): Point {
  return { x: clamp(p.x, 0, imgW), y: clamp(p.y, 0, imgH) };
}

/** Rectangle spanned by two corner points dragged in any direction. */
export function rectFromCorners(a: Point, b: Point): Rect {
  return { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(b.x - a.x), h: Math.abs(b.y - a.y) };
}

/** Intersect a rectangle with the image area. */
export function clampRect(r: Rect, imgW: number, imgH: number): Rect {
  const x1 = clamp(r.x, 0, imgW);
  const y1 = clamp(r.y, 0, imgH);
  const x2 = clamp(r.x + r.w, 0, imgW);
  const y2 = clamp(r.y + r.h, 0, imgH);
  return { x: x1, y: y1, w: Math.max(x2 - x1, 0), h: Math.max(y2 - y1, 0) };
}

/**
 * How far a shape with bounding box `box` may be moved by (dx, dy) without
 * leaving the image. Used to keep dragged boxes/polygons inside the image
 * (the shape keeps its size instead of being squashed at the edge).
 */
export function clampTranslation(box: Rect, dx: number, dy: number, imgW: number, imgH: number): Point {
  return {
    x: clamp(dx, -box.x, imgW - (box.x + box.w)),
    y: clamp(dy, -box.y, imgH - (box.y + box.h)),
  };
}

export function polygonBBox(points: Polygon): Rect {
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const x = Math.min(...xs);
  const y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

/** Shoelace formula; always >= 0. */
export function polygonArea(points: Polygon): number {
  let s = 0;
  for (let i = 0; i < points.length; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    s += x1 * y2 - x2 * y1;
  }
  return Math.abs(s) / 2;
}

export function translatePolygon(points: Polygon, dx: number, dy: number): Polygon {
  return points.map(([x, y]) => [x + dx, y + dy]);
}

/** Remove consecutive duplicate points and a repeated closing point. */
export function dedupePolygon(points: Polygon, eps = 1e-6): Polygon {
  const out: Polygon = [];
  for (const p of points) {
    const last = out[out.length - 1];
    if (!last || Math.abs(last[0] - p[0]) > eps || Math.abs(last[1] - p[1]) > eps) out.push(p);
  }
  if (out.length > 1) {
    const [f, l] = [out[0], out[out.length - 1]];
    if (Math.abs(f[0] - l[0]) <= eps && Math.abs(f[1] - l[1]) <= eps) out.pop();
  }
  return out;
}

export function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Round to 1/100 px (what the server stores). */
export function round2(v: number): number {
  return Math.round(v * 100) / 100;
}
