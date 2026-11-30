"use client";

/**
 * Client side of auto-label (open-vocabulary detection with the project's label names).
 *
 * The server returns every detection with score >= 0.05; the confidence slider
 * filters them here instantly. Suggestions live only in the browser until the
 * user accepts them (then they become normal annotations) or rejects them.
 */
import { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { newId } from "@/lib/annotations";
import type { Suggestion } from "@/lib/suggestions";

type ApiSuggestion = Omit<Suggestion, "id">;
export type AutoLabelMode = "text" | "examples" | "project" | "combined";
type AutoLabelResponse = {
  model: string;
  mode: AutoLabelMode;
  suggestions: ApiSuggestion[];
  inference_ms: number;
  encode_ms: number | null;
  examples_used: Record<string, number>;
  background?: boolean;
};
type LabelThreshold = { label_id: number; decisions: number; accepted: number; threshold: number | null };

// Low on purpose: open-vocabulary detectors give correct but unfamiliar objects
// low scores (often 0.05-0.2). Showing them and letting the user accept/reject
// beats hiding them (our evaluation: 2 % recall at 0.30 on litter).
const DEFAULT_THRESHOLD = 0.05;
const KEY = (projectId: number) => `autolabel-threshold-v2-${projectId}`; // v2: default changed from 0.30

/** Threshold remembered per project in this browser (a convenience; falls back to the default). */
function loadThreshold(projectId: number): number {
  try {
    const v = Number(window.localStorage.getItem(KEY(projectId)));
    return v > 0 && v < 1 ? v : DEFAULT_THRESHOLD;
  } catch {
    return DEFAULT_THRESHOLD;
  }
}

export function useAutoLabel(imageId: number, projectId: number) {
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [threshold, setThresholdState] = useState(DEFAULT_THRESHOLD);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastRun, setLastRun] = useState<{
    model: string; ms: number; total: number; mode: AutoLabelMode; examples: number; background: boolean;
  } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tiles, setTiles] = useState(false); // also search zoomed-in tiles (small objects, slower)
  // Hidden common-object names (a car is not forced into "bus"). null = the server decides.
  const [background, setBackground] = useState<boolean | null>(null);
  const [learned, setLearned] = useState(false); // use per-label thresholds learned from accept/reject
  const [learnedMap, setLearnedMap] = useState<Map<number, number>>(new Map());

  const [projectModel, setProjectModel] = useState(false); // a trained project model exists

  useEffect(() => {
    let cancelled = false;
    api.get<{ state: string }>(`/api/projects/${projectId}/model`)
      .then((m) => !cancelled && setProjectModel(m.state === "ready"), () => {});
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  const loadThresholds = useCallback(async () => {
    try {
      const list = await api.get<LabelThreshold[]>(`/api/projects/${projectId}/autolabel/thresholds`);
      setLearnedMap(new Map(list.filter((t) => t.threshold !== null).map((t) => [t.label_id, t.threshold as number])));
    } catch {
      /* optional feature: keep the old map */
    }
  }, [projectId]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    void loadThresholds();
  }, [loadThresholds]);

  /** Record accept/reject decisions (they teach the per-label thresholds). Fire and forget. */
  const sendFeedback = useCallback(
    (items: { label_id: number; score: number; accepted: boolean }[]) => {
      if (items.length === 0) return;
      void api.post(`/api/images/${imageId}/autolabel/feedback`, { items }).then(loadThresholds, () => {});
    },
    [imageId, loadThresholds],
  );

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- read a browser-only preference after mount
    setThresholdState(loadThreshold(projectId));
  }, [projectId]);

  const setThreshold = useCallback(
    (v: number) => {
      setThresholdState(v);
      try {
        window.localStorage.setItem(KEY(projectId), String(v));
      } catch {
        /* storage unavailable: keep it for this session only */
      }
    },
    [projectId],
  );

  /**
   * Run the detector; returns the new suggestions (null on error).
   * "text": the label names (+ synonyms). "examples": boxes already drawn in this
   * project's other images ("find more like this").
   */
  const run = useCallback(async (mode: AutoLabelMode = "text"): Promise<Suggestion[] | null> => {
    setBusy(true);
    setError(null);
    try {
      const t0 = performance.now();
      const res = await api.post<AutoLabelResponse>(
        `/api/images/${imageId}/autolabel`, { mode, tiles, ...(background === null ? {} : { background }) }, { timeoutMs: tiles ? 300_000 : 120_000 },
      );
      const list = res.suggestions.map((s) => ({ ...s, id: newId() }));
      setSuggestions(list);
      setSelectedId(null);
      setLastRun({
        model: res.model, ms: performance.now() - t0, total: res.suggestions.length, mode: res.mode,
        examples: Object.values(res.examples_used ?? {}).reduce((a, b) => a + b, 0),
        background: !!res.background,
      });
      return list;
    } catch (e) {
      setError((e as Error).message);
      return null;
    } finally {
      setBusy(false);
    }
  }, [imageId, tiles, background]);

  /** Remove suggestions from the list (after accepting or rejecting them). */
  const remove = useCallback((ids: string[]) => {
    if (ids.length === 0) return;
    const gone = new Set(ids);
    setSuggestions((list) => list.filter((s) => !gone.has(s.id)));
    setSelectedId((sel) => (sel && gone.has(sel) ? null : sel));
  }, []);

  const clear = useCallback(() => {
    setSuggestions([]);
    setSelectedId(null);
    setLastRun(null);
    setError(null);
  }, []);

  return {
    suggestions, threshold, setThreshold, busy, error, setError, lastRun,
    selectedId, setSelectedId, run, remove, clear,
    tiles, setTiles, background, setBackground, learned, setLearned, learnedMap, sendFeedback, projectModel,
    perLabel: learned ? learnedMap : undefined,
  };
}
