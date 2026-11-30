"use client";

/**
 * Interaction log overview (Export tab): effort per mode, assisted vs manual,
 * plus downloads of the raw logs as CSV for the evaluation scripts.
 */
import { useEffect, useState } from "react";
import Alert from "@/components/Alert";
import { api } from "@/lib/api";
import type { EffortSummary, ModeSummary } from "@/lib/types";

const fmt = (v: number | null, digits = 1) => (v === null ? "–" : v.toFixed(digits));

export default function EffortPanel({ projectId }: { projectId: number }) {
  const [summary, setSummary] = useState<EffortSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.get<EffortSummary>(`/api/projects/${projectId}/effort/summary`).then(setSummary, (e) => setError((e as Error).message));
  }, [projectId]);

  const rows: [string, (m: ModeSummary) => string][] = [
    ["Images worked on", (m) => String(m.images)],
    ["Editing sessions", (m) => String(m.sessions)],
    ["Annotations", (m) => String(m.annotations)],
    ["Active time", (m) => `${fmt(m.active_s / 60)} min`],
    ["Seconds per image", (m) => fmt(m.s_per_image)],
    ["Seconds per annotation", (m) => fmt(m.s_per_annotation)],
    ["Clicks + keys per annotation", (m) => fmt(m.actions_per_annotation)],
  ];

  return (
    <section className="max-w-3xl space-y-3 rounded-lg border border-slate-200 bg-white p-4">
      <div>
        <h2 className="font-medium">Interaction log</h2>
        <p className="text-sm text-slate-600">
          The editor records active time (paused when the tab is hidden or after 30 s without input), clicks, key
          presses and what happened to AI suggestions. Switch between assisted and manual mode in Settings to compare.
        </p>
      </div>
      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}
      {summary && (
        <>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-left text-slate-500">
                <th className="py-1 font-normal" />
                {summary.modes.map((m) => (
                  <th key={m.mode} className="py-1 text-right font-medium capitalize">{m.mode}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(([title, value]) => (
                <tr key={title} className="border-b border-slate-100">
                  <td className="py-1 text-slate-600">{title}</td>
                  {summary.modes.map((m) => (
                    <td key={m.mode} className="py-1 text-right tabular-nums">{value(m)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {summary.mixed_images > 0 && (
            <p className="text-xs text-slate-500">
              {summary.mixed_images} image(s) were edited in both modes and are left out of the numbers above.
            </p>
          )}
        </>
      )}
      <div className="flex flex-wrap gap-2 text-sm">
        <a href={`/api/projects/${projectId}/effort.csv`} className="rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-50">
          Download per-image CSV
        </a>
        <a href={`/api/projects/${projectId}/sessions.csv`} className="rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-50">
          Download sessions CSV (raw log)
        </a>
      </div>
    </section>
  );
}
