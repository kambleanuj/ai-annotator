import { describe, expect, it } from "vitest";
import { makeAIBox, makeAIPolygon, makeBox, newId, trackAIEdit, withPoints, withRect } from "./annotations";

describe("AI edit tracking (for the effort evaluation)", () => {
  const sam = makeAIPolygon(1, [[0, 0], [10, 0], [5, 8]], "sam", 0.93);
  const auto = makeAIBox(1, { x: 1, y: 1, w: 5, h: 5 }, "auto", 0.6);

  it("new AI annotations start as accepted_unchanged with their source", () => {
    expect([sam.source, sam.ai_status, sam.confidence]).toEqual(["sam", "accepted_unchanged", 0.93]);
    expect(auto.x).toBe(1);
  });

  it("geometry edits mark AI annotations as modified", () => {
    expect(trackAIEdit(sam, withPoints(sam, [[0, 0], [12, 0], [5, 8]])).ai_status).toBe("modified");
    expect(trackAIEdit(auto, withRect(auto, { x: 2, y: 1, w: 5, h: 5 })).ai_status).toBe("modified");
  });

  it("relabelling counts as a modification only for auto-label suggestions", () => {
    expect(trackAIEdit(sam, { ...sam, label_id: 2 }).ai_status).toBe("accepted_unchanged");
    expect(trackAIEdit(auto, { ...auto, label_id: 2 }).ai_status).toBe("modified");
  });

  it("manual annotations are never tagged", () => {
    const m = makeBox(1, { x: 0, y: 0, w: 3, h: 3 });
    expect(trackAIEdit(m, withRect(m, { x: 1, y: 0, w: 3, h: 3 })).ai_status).toBeNull();
  });
});

describe("ids", () => {
  it("newId produces RFC 4122 v4 UUIDs", () => {
    expect(newId()).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
  });
});
