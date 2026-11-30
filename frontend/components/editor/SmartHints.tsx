"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Annotation } from "@/lib/annotations";
import type { Issue, Label, SuggestLabelOut } from "@/lib/types";

const pct = (p: number) => `${Math.round(p * 100)} %`;

/**
 * "AI thinks: bottle 82 %": label suggestion for the selected shape (CLIP compares
 * the crop with the label names and the project's own boxes). Click to relabel.
 */
export function LabelGuess(p: {
  imageId: number;
  annotation: Annotation;
  labels: Map<number, Label>;
  onChoose: (labelId: number) => void;
}) {
  const { x, y, w, h } = p.annotation;
  const key = `${p.annotation.id}:${x}:${y}:${w}:${h}`;
  const [result, setResult] = useState<{ key: string; out: SuggestLabelOut | null }>({ key: "", out: null });

  useEffect(() => {
    let alive = true;
    const t = setTimeout(async () => {
      try {
        const out = await api.post<SuggestLabelOut>(`/api/images/${p.imageId}/suggest-label`, { box: [x, y, w, h] });
        if (alive) setResult({ key, out });
      } catch {
        if (alive) setResult({ key, out: null }); // a hint only: stay quiet on errors
      }
    }, 250); // not on every pixel of a drag
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [key, p.imageId, x, y, w, h]);

  const out = result.key === key ? result.out : null;
  if (!out || out.suggestions.length === 0) return null;
  const how = { names: "from the label names", both: "from the names and your boxes", examples: "from your own boxes" }[out.mode];
  return (
    <div className="mt-2 rounded border border-indigo-100 bg-indigo-50/60 p-2 text-xs" aria-live="polite">
      <p className="mb-1 text-slate-600" title={`CLIP compared this crop ${how} (${out.examples} example boxes).`}>
        AI thinks this is:
      </p>
      <div className="flex flex-wrap gap-1">
        {out.suggestions.map((s) => {
          const l = p.labels.get(s.label_id);
          if (!l) return null;
          const current = s.label_id === p.annotation.label_id;
          return (
            <button
              key={s.label_id}
              onClick={() => p.onChoose(s.label_id)}
              disabled={current}
              className={`flex items-center gap-1 rounded-full border px-2 py-0.5 ${
                current ? "border-indigo-300 bg-white text-slate-500" : "border-slate-300 bg-white hover:border-indigo-400"
              }`}
              title={current ? "Current label" : `Change label to ${l.name}`}
            >
              <span className="h-2 w-2 rounded-sm" style={{ background: l.color }} />
              {l.name} <span className="tabular-nums text-slate-500">{pct(s.probability)}</span>
              {current && " ✓"}
            </button>
          );
        })}
      </div>
    </div>
  );
}

const KIND_TEXT: Record<Issue["kind"], string> = {
  missed: "Possibly missed",
  wrong_label: "Label may be wrong",
  loose_box: "Box may not fit",
};

/**
 * Mistake finder for this image: the project model's confident disagreements with
 * the saved annotations, each with a one-click fix.
 */
export function IssuesPanel(p: {
  imageId: number;
  autoRun: boolean;
  annotations: Annotation[];
  labels: Map<number, Label>;
  saveFirst: () => Promise<boolean>;
  onAdd: (labelId: number, box: Issue["box"], score: number) => void;
  onRelabel: (annotationId: string, labelId: number) => void;
  onUseBox: (annotationId: string, box: Issue["box"]) => void;
  onSelect: (annotationId: string | null) => void;
  onFlag: (ids: string[]) => void;
}) {
  const [issues, setIssues] = useState<Issue[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { autoRun, onFlag } = p;

  async function run() {
    setBusy(true);
    setError(null);
    try {
      if (!(await p.saveFirst())) throw new Error("Save your changes first.");
      setIssues(await api.get<Issue[]>(`/api/images/${p.imageId}/issues`));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- opened from the project's mistake list
    if (autoRun) void run();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the editor opens
  }, [autoRun]);

  // Fixed / deleted annotations drop out of the list.
  const open = (issues ?? []).filter((i) => !i.annotation_id || p.annotations.some((a) => a.id === i.annotation_id));
  const flagged = open.map((i) => i.annotation_id).filter((x): x is string => !!x).join(",");
  useEffect(() => onFlag(flagged ? flagged.split(",") : []), [flagged, onFlag]);

  const dismiss = (i: Issue) => setIssues((list) => (list ?? []).filter((x) => x !== i));
  const name = (id: number | null) => (id === null ? "?" : p.labels.get(id)?.name ?? "?");

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-3">
      <div className="flex items-center gap-2">
        <h3 className="font-medium">Mistake finder</h3>
        <button
          onClick={() => void run()}
          disabled={busy}
          className="ml-auto rounded border border-slate-300 px-2 py-0.5 text-xs hover:bg-slate-50 disabled:opacity-50"
          title="Compare your annotations with the project model and list likely mistakes"
        >
          {busy ? "Checking…" : issues ? "Check again" : "Check this image"}
        </button>
      </div>
      {error && <p className="mt-1 text-xs text-red-700">{error}</p>}
      {issues && open.length === 0 && <p className="mt-1 text-xs text-slate-500">No likely mistakes found.</p>}
      <ul className="mt-1 space-y-1.5">
        {open.map((i, n) => (
          <li
            key={n}
            className="rounded border border-amber-200 bg-amber-50 p-2 text-xs"
            onMouseEnter={() => p.onSelect(i.annotation_id)}
          >
            <p className="font-medium text-amber-900">
              {KIND_TEXT[i.kind]} <span className="font-normal tabular-nums text-amber-700">({pct(i.score)})</span>
            </p>
            <p className="text-slate-700">
              {i.kind === "missed" && <>The model sees a <b>{name(i.suggested_label_id)}</b> that has no annotation.</>}
              {i.kind === "wrong_label" && (
                <>You chose <b>{name(i.label_id)}</b>, the model sees <b>{name(i.suggested_label_id)}</b>.</>
              )}
              {i.kind === "loose_box" && <>The model&apos;s box overlaps yours only {Math.round((i.iou ?? 0) * 100)} %.</>}
              {i.in_training && <span className="text-slate-500"> The model was trained on this image.</span>}
            </p>
            <div className="mt-1 flex gap-1">
              {i.kind === "missed" && (
                <Fix onClick={() => { p.onAdd(i.suggested_label_id, i.box, i.score); dismiss(i); }}>Add this box</Fix>
              )}
              {i.kind === "wrong_label" && i.annotation_id && (
                <Fix onClick={() => { p.onRelabel(i.annotation_id!, i.suggested_label_id); dismiss(i); }}>
                  Change to {name(i.suggested_label_id)}
                </Fix>
              )}
              {i.kind === "loose_box" && i.annotation_id && (
                <Fix onClick={() => { p.onUseBox(i.annotation_id!, i.box); dismiss(i); }}>Use the model&apos;s box</Fix>
              )}
              <button onClick={() => dismiss(i)} className="rounded px-2 py-0.5 text-slate-600 hover:bg-amber-100">
                It&apos;s fine
              </button>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Fix({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick} className="rounded bg-amber-600 px-2 py-0.5 font-medium text-white hover:bg-amber-700">
      {children}
    </button>
  );
}
