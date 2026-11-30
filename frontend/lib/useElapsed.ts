"use client";

import { useEffect, useState } from "react";

/**
 * Whole seconds since `active` became true (0 while inactive). Used to show
 * "still working… 5 s" when an AI request is slower than usual, so a slow
 * server never looks like a frozen UI.
 */
export function useElapsed(active: boolean): number {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    if (!active) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- reset when the request ends
      setSeconds(0);
      return;
    }
    const start = Date.now();
    const t = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 500);
    return () => clearInterval(t);
  }, [active]);
  return seconds;
}

/** Requests slower than this get a visible seconds counter. */
export const SLOW_AFTER_S = 3;
