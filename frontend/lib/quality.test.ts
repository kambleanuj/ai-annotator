import { describe, expect, it } from "vitest";
import { makeBox, makePolygon, type Annotation } from "./annotations";
import type { Polygon } from "./geometry";
import { findDuplicates, outlineFromBox, pointInPolygon, shapeIoU, sizeProblem } from "./quality";

const box = (label: number, x: number, y: number, w: number, h: number) => makeBox(label, { x, y, w, h });
const square = (label: number, x: number, y: number, s: number): Annotation =>
  makePolygon(label, [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]);

describe("minimum size", () => {
  it("accepts 4 x 4 px and larger", () => {
    expect(sizeProblem(box(1, 0, 0, 4, 4))).toBeNull();
    expect(sizeProblem(square(1, 0, 0, 10))).toBeNull();
  });
  it("rejects boxes and polygons with a side under 4 px", () => {
    expect(sizeProblem(box(1, 0, 0, 3.5, 40))).toBe("Box is only 3.5 × 40 px; the minimum is 4 × 4 px.");
    expect(sizeProblem(makePolygon(1, [[0, 0], [2, 0], [1, 20]]))).toMatch(/^Polygon is only 2 × 20 px/);
  });
  it("rejects polygon slivers whose box is big enough", () => {
    expect(sizeProblem(makePolygon(1, [[0, 0], [40, 4], [40, 4.1]]))).toMatch(/sliver/);
  });
});

describe("shape IoU", () => {
  it("point in polygon", () => {
    const tri: [number, number][] = [[0, 0], [10, 0], [0, 10]];
    expect(pointInPolygon(2, 2, tri)).toBe(true);
    expect(pointInPolygon(8, 8, tri)).toBe(false);
  });
  it("is exact for two boxes", () => {
    expect(shapeIoU(box(1, 0, 0, 10, 10), box(1, 5, 0, 10, 10))).toBeCloseTo(50 / 150, 6);
  });
  it("estimates polygon overlap closely", () => {
    // Same squares as the boxes above, but as polygons: true IoU = 1/3.
    expect(shapeIoU(square(1, 0, 0, 10), square(1, 5, 0, 10))).toBeCloseTo(1 / 3, 2);
    // Polygon vs box, identical area: IoU 1.
    expect(shapeIoU(square(1, 0, 0, 10), box(1, 0, 0, 10, 10))).toBeCloseTo(1, 2);
  });
  it("uses the real shape, not the bounding box", () => {
    // Two triangles filling opposite halves of the same 10 x 10 box: box IoU = 1, shape IoU ~ 0.
    const a = makePolygon(1, [[0, 0], [10, 0], [0, 10]]);
    const b = makePolygon(1, [[10, 0], [10, 10], [0, 10]]);
    expect(shapeIoU(a, b)).toBeLessThan(0.05);
  });
});

describe("duplicate warning", () => {
  const existing = box(1, 0, 0, 10, 10);
  it("flags a new same-label annotation with IoU > 0.5", () => {
    const n = box(1, 1, 1, 10, 10); // IoU 81/119 = 0.68
    const pairs = findDuplicates([n], [existing, n]);
    expect(pairs).toHaveLength(1);
    expect(pairs[0]).toMatchObject({ newId: n.id, otherId: existing.id });
    expect(pairs[0].iou).toBeCloseTo(81 / 119, 6);
  });
  it("ignores other labels and small overlaps", () => {
    const otherLabel = box(2, 1, 1, 10, 10);
    const small = box(1, 6, 0, 10, 10); // IoU 0.25
    expect(findDuplicates([otherLabel, small], [existing, otherLabel, small])).toEqual([]);
  });
  it("compares new annotations with each other, reporting each pair once", () => {
    const a = box(1, 50, 50, 10, 10);
    const b = box(1, 50, 50, 10, 11);
    const pairs = findDuplicates([a, b], [existing, a, b]);
    expect(pairs).toEqual([{ newId: b.id, otherId: a.id, iou: expect.any(Number) }]);
  });
});

describe("outlineFromBox", () => {
  const box = { ...makeBox(1, { x: 10, y: 10, w: 100, h: 50 }) };
  const fits: Polygon = [[12, 10], [110, 12], [108, 60], [10, 58]];

  it("replaces a box by an outline that fills it", () => {
    const o = outlineFromBox(box, fits);
    expect(o?.type).toBe("polygon");
    expect(o?.id).toBe(box.id);
    expect(o?.label_id).toBe(1);
    expect(o?.source).toBe("sam"); // user box outlined by SAM
    expect(o?.ai_status).toBe("accepted_unchanged");
  });

  it("keeps the box when SAM outlined only a part of it", () => {
    expect(outlineFromBox(box, [[10, 10], [40, 10], [40, 30], [10, 30]])).toBeNull();
  });

  it("keeps an AI box's source and status", () => {
    const ai = { ...box, source: "auto" as const, ai_status: "accepted_unchanged" as const, confidence: 0.4 };
    const o = outlineFromBox(ai, fits);
    expect(o?.source).toBe("auto");
    expect(o?.confidence).toBe(0.4);
  });

  it("ignores polygons and degenerate outlines", () => {
    expect(outlineFromBox({ ...box, type: "polygon" }, fits)).toBeNull();
    expect(outlineFromBox(box, [[10, 10], [110, 60]])).toBeNull();
  });
});
