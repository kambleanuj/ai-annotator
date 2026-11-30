import { describe, expect, it } from "vitest";
import { canRedo, canUndo, commit, createHistory, HISTORY_LIMIT, redo, undo } from "./history";

describe("undo/redo history", () => {
  it("undoes and redoes in order", () => {
    let h = createHistory("a");
    h = commit(h, "b");
    h = commit(h, "c");
    h = undo(h);
    expect(h.present).toBe("b");
    h = undo(h);
    expect(h.present).toBe("a");
    expect(canUndo(h)).toBe(false);
    h = redo(h);
    expect(h.present).toBe("b");
    h = redo(h);
    expect(h.present).toBe("c");
    expect(canRedo(h)).toBe(false);
  });

  it("a new action after undo discards the redo branch", () => {
    let h = commit(commit(createHistory(1), 2), 3);
    h = undo(h);
    h = commit(h, 99);
    expect(h.present).toBe(99);
    expect(canRedo(h)).toBe(false);
    expect(undo(h).present).toBe(2);
  });

  it("undo/redo at the ends are no-ops", () => {
    const h = createHistory("x");
    expect(undo(h)).toBe(h);
    expect(redo(h)).toBe(h);
  });

  it("committing the same object is ignored", () => {
    const h = createHistory({ v: 1 });
    expect(commit(h, h.present)).toBe(h);
  });

  it("keeps at most HISTORY_LIMIT past states", () => {
    let h = createHistory(0);
    for (let i = 1; i <= HISTORY_LIMIT + 50; i++) h = commit(h, i);
    expect(h.past.length).toBe(HISTORY_LIMIT);
  });
});
