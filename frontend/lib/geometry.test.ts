import { describe, expect, it } from "vitest";
import {
  clampPoint,
  clampRect,
  clampTranslation,
  dedupePolygon,
  fitView,
  imageToScreen,
  MAX_SCALE,
  panBy,
  polygonArea,
  polygonBBox,
  rectFromCorners,
  screenToImage,
  zoomAt,
  type View,
} from "./geometry";

const close = (a: { x: number; y: number }, b: { x: number; y: number }) => {
  expect(a.x).toBeCloseTo(b.x, 9);
  expect(a.y).toBeCloseTo(b.y, 9);
};

describe("screen <-> image conversion", () => {
  const v: View = { scale: 2, x: 100, y: 50 };

  it("maps the image origin to the view offset", () => {
    expect(imageToScreen({ x: 0, y: 0 }, v)).toEqual({ x: 100, y: 50 });
    expect(screenToImage({ x: 100, y: 50 }, v)).toEqual({ x: 0, y: 0 });
  });

  it("scales distances by the zoom factor", () => {
    expect(imageToScreen({ x: 10, y: 5 }, v)).toEqual({ x: 120, y: 60 });
    expect(screenToImage({ x: 120, y: 60 }, v)).toEqual({ x: 10, y: 5 });
  });

  it("round-trips for arbitrary views and points", () => {
    for (const view of [v, { scale: 0.137, x: -42.5, y: 7.25 }, { scale: 13, x: 0, y: -1000 }]) {
      for (const p of [{ x: 0, y: 0 }, { x: 1234.5, y: 0.25 }, { x: -3, y: 99999 }]) {
        close(screenToImage(imageToScreen(p, view), view), p);
      }
    }
  });
});

describe("view operations", () => {
  it("fitView centres a wide image and fits its width", () => {
    const v = fitView(1000, 500, 600, 600, 50); // 500 px available
    expect(v.scale).toBeCloseTo(0.5);
    expect(v.x).toBeCloseTo(50);
    expect(v.y).toBeCloseTo(175); // (600 - 250) / 2
  });

  it("fitView fits the height of a tall image", () => {
    const v = fitView(100, 1000, 800, 400, 0);
    expect(v.scale).toBeCloseTo(0.4);
    expect(imageToScreen({ x: 50, y: 500 }, v)).toEqual({ x: 400, y: 200 }); // image centre = stage centre
  });

  it("zoomAt keeps the image point under the cursor fixed", () => {
    const v: View = { scale: 1.5, x: 30, y: -20 };
    const cursor = { x: 321, y: 123 };
    const before = screenToImage(cursor, v);
    const zoomed = zoomAt(v, cursor, 2);
    expect(zoomed.scale).toBeCloseTo(3);
    close(screenToImage(cursor, zoomed), before);
  });

  it("zoomAt respects the maximum scale", () => {
    expect(zoomAt({ scale: 30, x: 0, y: 0 }, { x: 0, y: 0 }, 10).scale).toBe(MAX_SCALE);
  });

  it("panBy shifts only the offset", () => {
    expect(panBy({ scale: 2, x: 1, y: 1 }, 5, -3)).toEqual({ scale: 2, x: 6, y: -2 });
  });
});

describe("shapes", () => {
  it("rectFromCorners normalises any drag direction", () => {
    const r = { x: 10, y: 20, w: 30, h: 40 };
    expect(rectFromCorners({ x: 10, y: 20 }, { x: 40, y: 60 })).toEqual(r);
    expect(rectFromCorners({ x: 40, y: 60 }, { x: 10, y: 20 })).toEqual(r);
    expect(rectFromCorners({ x: 40, y: 20 }, { x: 10, y: 60 })).toEqual(r);
  });

  it("clampRect intersects with the image", () => {
    expect(clampRect({ x: -10, y: 5, w: 30, h: 100 }, 100, 50)).toEqual({ x: 0, y: 5, w: 20, h: 45 });
    expect(clampRect({ x: 200, y: 0, w: 10, h: 10 }, 100, 50).w).toBe(0);
  });

  it("clampPoint keeps points on the image", () => {
    expect(clampPoint({ x: -1, y: 60 }, 100, 50)).toEqual({ x: 0, y: 50 });
  });

  it("clampTranslation stops a shape at the image border without resizing it", () => {
    const box = { x: 80, y: 10, w: 15, h: 10 };
    expect(clampTranslation(box, 20, 0, 100, 50)).toEqual({ x: 5, y: 0 });
    expect(clampTranslation(box, -100, -100, 100, 50)).toEqual({ x: -80, y: -10 });
  });

  it("polygon area and bbox", () => {
    const tri: [number, number][] = [[0, 0], [4, 0], [0, 3]];
    expect(polygonArea(tri)).toBe(6);
    expect(polygonArea([...tri].reverse())).toBe(6);
    expect(polygonBBox(tri)).toEqual({ x: 0, y: 0, w: 4, h: 3 });
  });

  it("dedupePolygon removes repeated and closing points", () => {
    expect(dedupePolygon([[0, 0], [1, 0], [1, 0], [1, 1], [0, 0]])).toEqual([[0, 0], [1, 0], [1, 1]]);
  });
});
