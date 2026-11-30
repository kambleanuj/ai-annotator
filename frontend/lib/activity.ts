/**
 * Active-time clock for the effort evaluation.
 *
 * "Active time" = time the user is plausibly working on the image:
 *  - every user action (mouse press/move, key, wheel) calls touch(now);
 *  - the gap between two actions counts in full up to IDLE_MS (30 s); a longer
 *    gap counts as IDLE_MS only (thinking time yes, a coffee break no);
 *  - pause(now) stops the clock (tab hidden); the next touch restarts it.
 *
 * Pure class with explicit timestamps (milliseconds), so it is easy to test.
 */
export const IDLE_MS = 30_000;

export class ActivityClock {
  private last: number | null = null;
  private total = 0;

  constructor(private readonly idleMs = IDLE_MS) {}

  /** A user action happened at `now` (also starts / restarts the clock). */
  touch(now: number): void {
    if (this.last !== null) this.total += Math.min(Math.max(now - this.last, 0), this.idleMs);
    this.last = now;
  }

  /** Stop counting (tab hidden). Time since the last action still counts, up to the idle limit. */
  pause(now: number): void {
    this.touch(now);
    this.last = null;
  }

  get running(): boolean {
    return this.last !== null;
  }

  /** Active milliseconds so far, including the current (capped) gap. */
  activeMs(now: number): number {
    const open = this.last === null ? 0 : Math.min(Math.max(now - this.last, 0), this.idleMs);
    return this.total + open;
  }
}
