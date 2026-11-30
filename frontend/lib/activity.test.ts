import { describe, expect, it } from "vitest";
import { ActivityClock } from "./activity";

describe("ActivityClock", () => {
  it("counts nothing before the first action", () => {
    expect(new ActivityClock(30_000).activeMs(5_000)).toBe(0);
  });

  it("counts gaps between actions", () => {
    const c = new ActivityClock(30_000);
    c.touch(0);
    c.touch(2_000);
    c.touch(5_000);
    expect(c.activeMs(5_000)).toBe(5_000);
  });

  it("caps a long gap at the idle limit", () => {
    const c = new ActivityClock(30_000);
    c.touch(0);
    c.touch(10_000);
    c.touch(110_000); // 100 s break counts as 30 s
    expect(c.activeMs(110_000)).toBe(40_000);
  });

  it("includes the open gap, capped, without a new action", () => {
    const c = new ActivityClock(30_000);
    c.touch(0);
    expect(c.activeMs(12_000)).toBe(12_000);
    expect(c.activeMs(500_000)).toBe(30_000);
  });

  it("stops while paused (hidden tab) and restarts on the next action", () => {
    const c = new ActivityClock(30_000);
    c.touch(0);
    c.pause(4_000); // tab hidden
    expect(c.running).toBe(false);
    expect(c.activeMs(60_000)).toBe(4_000); // hidden time not counted
    c.touch(60_000); // back
    c.touch(61_000);
    expect(c.activeMs(61_000)).toBe(5_000);
  });

  it("ignores clocks going backwards", () => {
    const c = new ActivityClock(30_000);
    c.touch(10_000);
    c.touch(9_000);
    expect(c.activeMs(9_000)).toBe(0);
  });
});
