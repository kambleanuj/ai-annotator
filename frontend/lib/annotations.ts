/**
 * Annotation data as used by the editor (mirrors the API's AnnotationOut /
 * AnnotationIn). All coordinates are IMAGE pixels (see lib/geometry.ts).
 */
import { polygonBBox, round2, type Polygon, type Rect } from "./geometry";

export type AnnotationType = "bbox" | "polygon";
export type AnnotationSource = "manual" | "sam" | "auto";
export type AIStatus = "accepted_unchanged" | "modified" | "rejected";

export type Annotation = {
  id: string;
  label_id: number;
  type: AnnotationType;
  x: number;
  y: number;
  w: number;
  h: number;
  points: Polygon | null;
  source: AnnotationSource;
  ai_status: AIStatus | null;
  confidence: number | null;
};

export type AnnotationSet = {
  revision: number;
  image_status: "unlabeled" | "in_progress" | "done";
  annotations: (Annotation & { area: number })[];
};

/**
 * Random UUID v4. crypto.randomUUID() only exists on HTTPS or localhost, so
 * fall back to getRandomValues when the app is opened via a LAN IP over HTTP.
 */
export function newId(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  const b = crypto.getRandomValues(new Uint8Array(16));
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}

export function makeBox(labelId: number, r: Rect): Annotation {
  return {
    id: newId(), label_id: labelId, type: "bbox",
    x: round2(r.x), y: round2(r.y), w: round2(r.w), h: round2(r.h),
    points: null, source: "manual", ai_status: null, confidence: null,
  };
}

export function makePolygon(labelId: number, points: Polygon): Annotation {
  return withPoints(
    { id: newId(), label_id: labelId, type: "polygon", x: 0, y: 0, w: 0, h: 0, points: null,
      source: "manual", ai_status: null, confidence: null },
    points,
  );
}

/** Copy of a polygon annotation with new points (bounding box kept in sync). */
export function withPoints(a: Annotation, points: Polygon): Annotation {
  const pts: Polygon = points.map(([x, y]) => [round2(x), round2(y)]);
  const b = polygonBBox(pts);
  return { ...a, points: pts, x: b.x, y: b.y, w: round2(b.w), h: round2(b.h) };
}

/** Copy of a box annotation with a new rectangle. */
export function withRect(a: Annotation, r: Rect): Annotation {
  return { ...a, x: round2(r.x), y: round2(r.y), w: round2(r.w), h: round2(r.h) };
}

/** Fields the API accepts when saving. */
export function toApi(a: Annotation) {
  const { id, label_id, type, x, y, w, h, points, source, ai_status, confidence } = a;
  return { id, label_id, type, x, y, w, h, points, source, ai_status, confidence };
}

/** Strip server-only fields (area, timestamps...) from loaded annotations. */
export function fromApi(a: Annotation): Annotation {
  return toApi(a) as Annotation;
}

/**
 * Evaluation bookkeeping: if the user changes an AI-created annotation, its
 * `ai_status` goes from "accepted_unchanged" to "modified".
 * - Geometry change (move, resize, vertex edit) always counts.
 * - Label change counts only for auto-label suggestions (the detector chose
 *   that label); for SAM the user always picks the label, so it doesn't.
 */
export function trackAIEdit(before: Annotation, after: Annotation): Annotation {
  if (before.source === "manual" || after.ai_status !== "accepted_unchanged") return after;
  const geometryChanged =
    before.type !== after.type ||
    before.x !== after.x ||
    before.y !== after.y ||
    before.w !== after.w ||
    before.h !== after.h ||
    JSON.stringify(before.points) !== JSON.stringify(after.points);
  const labelChanged = before.label_id !== after.label_id;
  if (geometryChanged || (labelChanged && before.source === "auto")) return { ...after, ai_status: "modified" };
  return after;
}

/** Annotation created from an AI result the user accepted. */
export function makeAIPolygon(labelId: number, points: Polygon, source: AnnotationSource, confidence: number | null): Annotation {
  return { ...makePolygon(labelId, points), source, ai_status: "accepted_unchanged", confidence };
}

export function makeAIBox(labelId: number, r: Rect, source: AnnotationSource, confidence: number | null): Annotation {
  return { ...makeBox(labelId, r), source, ai_status: "accepted_unchanged", confidence };
}
