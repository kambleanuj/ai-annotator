"use client";

/**
 * Debounced autosave for one image's annotation list.
 *
 * - Every change marks the state "dirty"; 800 ms after the last change it is
 *   saved with PUT /api/images/{id}/annotations.
 * - Only one save runs at a time. Changes made during a save are saved right
 *   after it finishes.
 * - `flush()` saves immediately and resolves when everything is stored
 *   (used before switching images, marking done, Ctrl+S).
 * - The server's `revision` is sent with every save; a 409 means the image was
 *   changed elsewhere, and autosave stops instead of overwriting it.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "./api";
import { toApi, type Annotation, type AnnotationSet } from "./annotations";

export type SaveState =
  | { kind: "saved" }
  | { kind: "dirty" }
  | { kind: "saving" }
  | { kind: "error"; message: string }
  | { kind: "conflict"; message: string };

const DEBOUNCE_MS = 800;

export function useAutosave(
  imageId: number,
  initialRevision: number,
  initial: Annotation[],
  present: Annotation[],
  onSaved: (res: AnnotationSet) => void,
) {
  const [state, setState] = useState<SaveState>({ kind: "saved" });
  const revision = useRef(initialRevision);
  const saved = useRef(initial); // last list the server confirmed
  const latest = useRef(present);
  const running = useRef<Promise<boolean> | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const stopped = useRef(false); // after a conflict
  const onSavedRef = useRef(onSaved);

  useEffect(() => {
    latest.current = present;
    onSavedRef.current = onSaved;
  });

  /** Save the latest list once (unless nothing changed). Returns success. */
  const saveOnce = useCallback(async (): Promise<boolean> => {
    const snapshot = latest.current;
    if (snapshot === saved.current) return true;
    if (stopped.current) return false;
    setState({ kind: "saving" });
    try {
      const res = await api.put<AnnotationSet>(`/api/images/${imageId}/annotations`, {
        revision: revision.current,
        annotations: snapshot.map(toApi),
      });
      revision.current = res.revision;
      saved.current = snapshot;
      onSavedRef.current(res);
      setState(latest.current === snapshot ? { kind: "saved" } : { kind: "dirty" });
      return true;
    } catch (e) {
      const err = e as ApiError;
      if (err.status === 409) {
        stopped.current = true;
        setState({ kind: "conflict", message: err.message });
      } else {
        setState({ kind: "error", message: err.message });
      }
      return false;
    }
  }, [imageId]);

  /** Save now; waits for a running save first, then saves anything newer. */
  const flush = useCallback(async (): Promise<boolean> => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    // Loop: if the user changed something while we were saving, save again.
    for (;;) {
      while (running.current) await running.current;
      if (latest.current === saved.current) return true;
      running.current = saveOnce();
      const ok = await running.current;
      running.current = null;
      if (!ok) return false;
    }
  }, [saveOnce]);

  // Schedule a save whenever the list changes.
  useEffect(() => {
    if (present === saved.current || stopped.current) return;
    setState((s) => (s.kind === "saving" ? s : { kind: "dirty" }));
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => void flush(), DEBOUNCE_MS);
  }, [present, flush]);

  // Warn before closing the tab with unsaved changes.
  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      if (latest.current !== saved.current) e.preventDefault();
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, []);

  return { state, flush, revision };
}
