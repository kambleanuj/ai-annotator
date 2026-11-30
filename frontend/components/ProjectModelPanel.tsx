"use client";

/**
 * "Project model": fine-tune a small detector (YOLO11n) on this project's
 * finished images, so auto-label learns the user's own classes and image style.
 * Training runs in the background on the server; this panel polls its progress.
 */
import { useCallback, useEffect, useState } from "react";
import Alert from "@/components/Alert";
import { api } from "@/lib/api";
import type { ProjectModelStatus } from "@/lib/types";

export default function ProjectModelPanel({ projectId }: { projectId: number }) {
  const [st, setSt] = useState<ProjectModelStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setSt(await api.get<ProjectModelStatus>(`/api/projects/${projectId}/model`));
    } catch (e) {
      setError((e as Error).message);
    }
  }, [projectId]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch; state is set after the response
    void load();
  }, [load]);

  // Poll while training.
  useEffect(() => {
    if (st?.state !== "training") return;
    const t = setInterval(() => void load(), 3000);
    return () => clearInterval(t);
  }, [st?.state, load]);

  async function setAuto(on: boolean) {
    setError(null);
    try {
      await api.patch(`/api/projects/${projectId}`, { auto_retrain: on });
      await load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function train() {
    setError(null);
    try {
      setSt(await api.post<ProjectModelStatus>(`/api/projects/${projectId}/model/train`));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  if (!st) return null;
  const enough = st.done_images >= st.min_images;
  const pct = st.epochs ? Math.round((100 * (st.epoch ?? 0)) / st.epochs) : 0;

  return (
    <section className="space-y-2 rounded-lg border border-slate-200 bg-white p-4 text-sm">
      <h3 className="font-medium">Project model (auto-label that learns from your work)</h3>
      <p className="text-slate-600">
        Trains a small detector on the images you marked <b>done</b>, so auto-label learns this project&apos;s own
        classes and image style. Useful when label names alone don&apos;t work well. Runs on the server in the
        background (a few minutes on a CPU); you can keep annotating.
      </p>
      {st.state === "training" && (
        <div>
          <div className="h-2 overflow-hidden rounded bg-slate-100">
            <div className="h-full bg-indigo-500 transition-all" style={{ width: `${pct}%` }} />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            {st.trigger === "auto" ? "Started automatically · " : ""}Training on {st.images} images · epoch {st.epoch ?? 0} / {st.epochs}
            {st.map50 !== null && ` · validation mAP@0.5 ${st.map50.toFixed(2)}`}
          </p>
        </div>
      )}
      {st.state === "ready" && (
        <p className="text-emerald-700">
          Ready: trained on {st.images} images, validation mAP@0.5 {st.map50?.toFixed(2) ?? "–"}. Use it in the editor
          with <b>Auto-label → Project model</b>.
          {st.labels_changed && " Labels changed since then: retrain to include them."}
        </p>
      )}
      {st.state === "failed" && <Alert>Training failed: {st.error}</Alert>}
      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}
      <div className="flex items-center gap-3">
        <button
          onClick={() => void train()}
          disabled={!enough || st.state === "training"}
          className="rounded bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          {st.state === "ready" || st.state === "failed" ? "Retrain" : "Train project model"}
        </button>
        <span className="text-xs text-slate-500">
          {st.done_images} image(s) marked done{!enough && ` · needs at least ${st.min_images}`}
        </span>
      </div>
      <label className="flex items-start gap-2 pt-1">
        <input type="checkbox" checked={st.auto_retrain} onChange={(e) => void setAuto(e.target.checked)} className="mt-0.5" />
        <span>
          <b>Retrain automatically</b> as you mark images done (first at {st.min_images} images, then every 10 more), so
          auto-label keeps getting better while you work. Training uses half of the server&apos;s CPU at low priority.
          {st.auto_retrain && st.next_auto_at !== null && st.state !== "training" && (
            <span className="block text-xs text-slate-500">
              Next automatic training when {st.next_auto_at} images are done (now {st.done_images}).
            </span>
          )}
        </span>
      </label>
    </section>
  );
}
