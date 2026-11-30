import { describe, expect, it } from "vitest";
import { makeBox } from "./annotations";
import { boxIoU, duplicateIds, visibleSuggestions, type Suggestion } from "./suggestions";

const sug = (id: string, label: number, score: number, bbox: [number, number, number, number]): Suggestion => ({
  id, label_id: label, score, bbox, polygon: null,
});

describe("boxIoU", () => {
  it("identical, disjoint, half-overlapping", () => {
    const a = { x: 0, y: 0, w: 10, h: 10 };
    expect(boxIoU(a, a)).toBe(1);
    expect(boxIoU(a, { x: 20, y: 0, w: 10, h: 10 })).toBe(0);
    expect(boxIoU(a, { x: 5, y: 0, w: 10, h: 10 })).toBeCloseTo(50 / 150);
  });
  it("touching edges is zero, degenerate boxes don't divide by zero", () => {
    expect(boxIoU({ x: 0, y: 0, w: 10, h: 10 }, { x: 10, y: 0, w: 5, h: 5 })).toBe(0);
    expect(boxIoU({ x: 0, y: 0, w: 0, h: 0 }, { x: 0, y: 0, w: 0, h: 0 })).toBe(0);
  });
});

describe("duplicates and visibility", () => {
  const existing = [makeBox(1, { x: 0, y: 0, w: 10, h: 10 })];
  const all = [
    sug("dup", 1, 0.9, [1, 0, 10, 10]), // same label, IoU 0.82 -> duplicate
    sug("other-label", 2, 0.8, [1, 0, 10, 10]), // overlaps, but different label
    sug("new", 1, 0.6, [50, 50, 10, 10]),
    sug("weak", 1, 0.1, [80, 80, 5, 5]),
  ];

  it("only same-label overlaps count as duplicates", () => {
    expect([...duplicateIds(all, existing)]).toEqual(["dup"]);
  });

  it("threshold and duplicates filter the visible list", () => {
    const vis = visibleSuggestions(all, 0.3, duplicateIds(all, existing));
    expect(vis.map((s) => s.id)).toEqual(["other-label", "new"]);
    expect(visibleSuggestions(all, 0.05, new Set()).length).toBe(4);
  });
});

describe("learned per-label thresholds", () => {
  it("override the slider only for labels that have one", () => {
    const list = [sug("a", 1, 0.08, [0, 0, 5, 5]), sug("b", 2, 0.08, [0, 0, 5, 5]), sug("c", 2, 0.5, [9, 9, 5, 5])];
    const vis = visibleSuggestions(list, 0.3, new Set(), new Map([[1, 0.05]]));
    expect(vis.map((s) => s.id)).toEqual(["a", "c"]);
  });
});
