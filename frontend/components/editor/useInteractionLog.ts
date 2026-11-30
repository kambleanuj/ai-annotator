"use client";

/**
 * Interaction logging for one editor visit of one image ("session").
 *
 * Counts what the user does and measures active time (lib/activity.ts), then
 * reports the running totals to the server:
 *   PUT /api/images/{imageId}/sessions/{sessionId}
 * every 10 s while something changed, when the tab is hidden, and when the
 * editor closes. Reports are idempotent (the server keeps the maximum of each
 * counter), so a lost or repeated report does no harm.
 *
 * Logging must never get in the way of annotating: failures are silent and
 * simply retried with the next report.
 */
import { useCallback, useEffect, useRef } from "react";
import { newId } from "@/lib/annotations";
import { ActivityClock } from "@/lib/activity";
import type { AnnotationMode } from "@/lib/types";

/** Counters the editor increments (clicks and key presses are counted here automatically). */
export type Counter =
  | "manual_created" | "edits" | "deletions" | "undos"
  | "sam_prompts" | "sam_accepted"
  | "auto_runs" | "auto_suggested" | "auto_accepted" | "auto_rejected";

type Counts = Record<Counter | "clicks" | "key_presses", number>;

const REPORT_EVERY_MS = 10_000;
const MODIFIER_KEYS = new Set(["Shift", "Control", "Alt", "Meta", "CapsLock"]);

const zero = (): Counts => ({
  clicks: 0, key_presses: 0, manual_created: 0, edits: 0, deletions: 0, undos: 0,
  sam_prompts: 0, sam_accepted: 0, auto_runs: 0, auto_suggested: 0, auto_accepted: 0, auto_rejected: 0,
});

export function useInteractionLog(imageId: number, mode: AnnotationMode, annotationCount: number) {
  const sessionId = useRef<string>("");
  const counts = useRef<Counts>(zero());
  const clock = useRef(new ActivityClock());
  const started = useRef(0);
  const lastSent = useRef("");
  const annCount = useRef(annotationCount);

  useEffect(() => {
    annCount.current = annotationCount;
  }, [annotationCount]);

  const count = useCallback((name: Counter, n = 1) => {
    counts.current[name] += n;
  }, []);

  useEffect(() => {
    // New session per image visit (the editor is re-mounted per image).
    sessionId.current = newId();
    counts.current = zero();
    clock.current = new ActivityClock();
    started.current = performance.now();
    lastSent.current = "";
    if (document.visibilityState === "visible") clock.current.touch(started.current);

    const report = (final: boolean) => {
      const now = performance.now();
      const active = Math.round(clock.current.activeMs(now));
      const c = counts.current;
      const changes = JSON.stringify([active, c, annCount.current]);
      if (changes === lastSent.current) return; // nothing new (wall time alone isn't news)
      const anything = active >= 1000 || Object.values(c).some((v) => v > 0);
      if (!anything) return; // opened and left at once: not a work session
      lastSent.current = changes;
      const body = {
        mode,
        active_ms: active,
        wall_ms: Math.round(now - started.current),
        ...c,
        annotations_at_end: annCount.current,
      };
      fetch(`/api/images/${imageId}/sessions/${sessionId.current}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        keepalive: final, // lets the request finish while the page is closing
      }).catch(() => {
        lastSent.current = ""; // try again with the next report
      });
    };

    const touch = () => clock.current.touch(performance.now());
    const onPointerDown = () => {
      counts.current.clicks++;
      touch();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.repeat && !MODIFIER_KEYS.has(e.key)) counts.current.key_presses++;
      touch();
    };
    const onVisibility = () => {
      if (document.visibilityState === "hidden") {
        clock.current.pause(performance.now());
        report(true);
      } else {
        touch();
      }
    };
    const onPageHide = () => report(true);

    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("pointermove", touch, { passive: true });
    window.addEventListener("wheel", touch, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", onPageHide);
    const timer = setInterval(() => report(false), REPORT_EVERY_MS);

    return () => {
      clearInterval(timer);
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("pointermove", touch);
      window.removeEventListener("wheel", touch);
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", onPageHide);
      report(true); // editor closed (navigated to another image or page)
    };
  }, [imageId, mode]);

  return { count };
}
