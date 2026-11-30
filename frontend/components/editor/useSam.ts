"use client";

/**
 * Client side of click-to-segment (SAM).
 *
 * - On open: ask the server to encode this image ("prepare"), then the next
 *   image too, so moving on with → is instant.
 * - Every prompt change (click, negative click, box) re-runs the prediction
 *   with ALL current prompts. If the user clicks faster than the server
 *   answers, only the newest answer is shown (request counter).
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { SLOW_AFTER_S, useElapsed } from "@/lib/useElapsed";

// Generous limits: the first encode on a slow CPU can take a few seconds.
const PREPARE_TIMEOUT_MS = 120_000;
const PREDICT_TIMEOUT_MS = 60_000;
import type { Rect } from "@/lib/geometry";
import type { SamPoint } from "./EditorCanvas";

export type SamResult = {
  found: boolean;
  polygon: [number, number][] | null;
  bbox: [number, number, number, number] | null;
  area: number | null;
  parts: number;
  score: number;
  inference_ms: number;
  embed_ms: number | null;
};

type ModelState = { status: "not_loaded" | "loading" | "ready" | "error"; model: string; device: string; error: string | null };

export function useSam(imageId: number, nextImageId: number | null, enabled = true) {
  const [model, setModel] = useState<ModelState | null>(null);
  const [prepared, setPrepared] = useState<"no" | "working" | "yes" | "failed">("no");
  const [points, setPoints] = useState<SamPoint[]>([]);
  const [box, setBoxState] = useState<Rect | null>(null);
  const [result, setResult] = useState<SamResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestNo = useRef(0);

  // Model status: poll while the server is still loading the model.
  useEffect(() => {
    if (!enabled) return; // manual mode: no AI requests at all
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const s = await api.get<{ sam: ModelState }>("/api/ai/status");
        if (cancelled) return;
        setModel(s.sam);
        if (s.sam.status === "loading" || s.sam.status === "not_loaded") timer = setTimeout(poll, 2000);
      } catch {
        if (!cancelled) timer = setTimeout(poll, 4000);
      }
    }
    poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [enabled]);

  // Encode this image, then pre-encode the next one in the background.
  useEffect(() => {
    if (!enabled || model?.status !== "ready") return;
    let cancelled = false;
    (async () => {
      setPrepared("working");
      try {
        await api.post(`/api/images/${imageId}/sam/prepare`, undefined, { timeoutMs: PREPARE_TIMEOUT_MS });
        if (!cancelled) setPrepared("yes");
        if (nextImageId) void api.post(`/api/images/${nextImageId}/sam/prepare`).catch(() => {});
      } catch (e) {
        if (!cancelled) {
          setPrepared("failed");
          setError((e as Error).message);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [enabled, model?.status, imageId, nextImageId]);

  const run = useCallback(
    async (pts: SamPoint[], b: Rect | null) => {
      const my = ++requestNo.current;
      if (pts.length === 0 && !b) {
        setResult(null);
        setBusy(false);
        return;
      }
      if (b === null && !pts.some((p) => p.label === 1)) {
        setResult(null); // only negative clicks: nothing to segment yet
        return;
      }
      setBusy(true);
      setError(null);
      try {
        const res = await api.post<SamResult>(`/api/images/${imageId}/sam/predict`, {
          points: pts.map((p) => [p.x, p.y]),
          labels: pts.map((p) => p.label),
          box: b ? [b.x, b.y, b.x + b.w, b.y + b.h] : null,
        }, { timeoutMs: PREDICT_TIMEOUT_MS });
        if (my !== requestNo.current) return; // a newer request is on its way
        setResult(res.found ? res : null);
        if (!res.found) setError("SAM found no object for these prompts.");
      } catch (e) {
        if (my === requestNo.current) setError((e as Error).message);
      } finally {
        if (my === requestNo.current) setBusy(false);
      }
    },
    [imageId],
  );

  const addPoint = useCallback(
    (p: SamPoint) => {
      const next = [...points, p];
      setPoints(next);
      void run(next, box);
    },
    [points, box, run],
  );

  const setBox = useCallback(
    (r: Rect) => {
      setBoxState(r);
      void run(points, r);
    },
    [points, run],
  );

  const undoLastPrompt = useCallback(() => {
    if (points.length) {
      const next = points.slice(0, -1);
      setPoints(next);
      void run(next, box);
    } else if (box) {
      setBoxState(null);
      void run(points, null);
    }
  }, [points, box, run]);

  const clear = useCallback(() => {
    requestNo.current++;
    setPoints([]);
    setBoxState(null);
    setResult(null);
    setBusy(false);
    setError(null);
  }, []);

  const hasPrompts = points.length > 0 || box !== null;
  const waited = useElapsed(busy);
  const slow = waited >= SLOW_AFTER_S ? ` ${waited} s (slower than usual; the server may be busy)` : "";

  const chip =
    !model || model.status === "not_loaded"
      ? { color: "bg-slate-300", text: "AI: connecting…" }
      : model.status === "loading"
        ? { color: "bg-amber-400", text: "AI: loading model…" }
        : model.status === "error"
          ? { color: "bg-red-500", text: "AI: model failed to load" }
          : prepared === "working"
            ? { color: "bg-sky-500", text: "AI: preparing image…" }
            : prepared === "failed"
              ? { color: "bg-red-500", text: "AI: could not prepare image" }
              : { color: "bg-emerald-500", text: "AI: ready (S = smart tool)" };

  const statusText = error
    ? `⚠ ${error}`
    : model?.status !== "ready"
      ? "The AI model is still loading…"
      : busy
        ? prepared === "working"
          ? `Preparing image (first time only)…${slow}`
          : `Segmenting…${slow}`
        : result
          ? `Score ${result.score.toFixed(2)}${result.parts > 1 ? ` · ${result.parts} parts, largest shown` : ""} · 1–9 = accept with that label (Enter = current label, add Shift for a box) · click/Alt-click to refine · Esc = discard`
          : "Click an object (Alt/right-click = not this) or drag a box around it";

  return {
    points,
    box,
    result,
    busy,
    hasPrompts,
    addPoint,
    setBox,
    undoLastPrompt,
    clear,
    chip,
    statusText,
    modelInfo: model ? `${model.model} on ${model.device}${model.error ? ` — ${model.error}` : ""}` : "",
  };
}
