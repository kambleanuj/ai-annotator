/**
 * Auto-label suggestions: detections that are shown to the user but NOT saved
 * until accepted. Pure helpers (unit-tested in suggestions.test.ts).
 */
import type { Annotation } from "./annotations";
import type { Rect } from "./geometry";

export type Suggestion = {
  id: string; // client-side id, so the UI can select / accept / reject one
  label_id: number;
  score: number;
  bbox: [number, number, number, number]; // x, y, w, h in image pixels
  polygon: [number, number][] | null;
};

export const toRect = (b: [number, number, number, number]): Rect => ({ x: b[0], y: b[1], w: b[2], h: b[3] });

/** Intersection over union of two axis-aligned boxes. */
export function boxIoU(a: Rect, b: Rect): number {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Suggestions that duplicate an existing annotation (same label, box IoU > threshold).
 * Hidden by default, so running auto-label again doesn't re-suggest accepted objects.
 */
export function duplicateIds(suggestions: Suggestion[], annotations: Annotation[], threshold = 0.5): Set<string> {
  const out = new Set<string>();
  for (const s of suggestions) {
    const r = toRect(s.bbox);
    if (annotations.some((a) => a.label_id === s.label_id && boxIoU(r, a) > threshold)) out.add(s.id);
  }
  return out;
}

/**
 * Suggestions to show: above the confidence threshold and not duplicates.
 * `perLabel` (learned from the user's accept/reject history) overrides the
 * slider for labels that have one.
 */
export function visibleSuggestions(
  all: Suggestion[],
  threshold: number,
  duplicates: Set<string>,
  perLabel?: Map<number, number>,
): Suggestion[] {
  return all.filter((s) => s.score >= (perLabel?.get(s.label_id) ?? threshold) && !duplicates.has(s.id));
}
