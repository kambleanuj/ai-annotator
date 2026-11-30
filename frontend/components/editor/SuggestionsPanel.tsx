"use client";

/** Sidebar panel to review auto-label suggestions: threshold slider, accept/reject one or all. */
import type { Suggestion } from "@/lib/suggestions";
import type { Label } from "@/lib/types";
import type { AutoLabelMode, useAutoLabel } from "./useAutoLabel";

export default function SuggestionsPanel(props: {
  auto: ReturnType<typeof useAutoLabel>;
  visible: Suggestion[];
  hiddenDuplicates: number;
  labels: Map<number, Label>;
  onAccept: (list: Suggestion[], asMask: boolean) => void;
  onReject: (list: Suggestion[]) => void;
  onRun: (mode: AutoLabelMode) => void;
}) {
  const { auto, visible } = props;
  const below = auto.suggestions.length - visible.length - props.hiddenDuplicates;

  return (
    <section className="rounded-lg border border-slate-200 bg-white p-3">
      <h3 className="mb-2 font-medium">Find objects automatically</h3>
      <button
        onClick={() => props.onRun("text")}
        disabled={auto.busy}
        className={`flex w-full items-center justify-center gap-2 rounded bg-indigo-600 px-3 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 ${auto.busy ? "ai-sweep" : ""}`}
        title="The AI looks for every label of this project in the image (A)"
      >
        {auto.busy ? "Looking…" : "Find my labels in this image"}
        <span className="kbd">A</span>
      </button>
      {auto.error && <p className="mb-2 rounded bg-red-50 px-2 py-1 text-xs text-red-700">{auto.error}</p>}

      {!auto.lastRun && !auto.busy && !auto.error && (
        <p className="text-xs text-slate-500">
          The AI suggests boxes for your labels as dashed outlines. Keep the good ones (✓) and remove the wrong ones (✕).
        </p>
      )}

      {auto.lastRun && (
        <>
          <label className="block text-xs text-slate-600">
            Show suggestions the AI is at least <b className="tabular-nums">{Math.round(auto.threshold * 100)} %</b> sure of
            <input
              type="range"
              min={0.01}
              max={0.95}
              step={0.01}
              value={auto.threshold}
              onChange={(e) => auto.setThreshold(Number(e.target.value))}
              onMouseUp={(e) => e.currentTarget.blur()} // give keyboard shortcuts back to the editor
              className="mt-1 w-full"
            />
          </label>
          <p
            className="mt-1 text-xs text-slate-500"
            title={`${auto.lastRun.model} · ${(auto.lastRun.ms / 1000).toFixed(1)} s${auto.lastRun.mode === "examples" ? ` · from ${auto.lastRun.examples} example boxes` : ""}`}
          >
            {visible.length === 0 && below === 0 && props.hiddenDuplicates === 0
              ? "The AI found nothing for your labels here. Draw the boxes yourself, or add a label for what you see."
              : `${visible.length} suggestion(s) shown`}
            {below > 0 && ` · ${below} less sure hidden`}
            {props.hiddenDuplicates > 0 && ` · ${props.hiddenDuplicates} you already have`}
            {auto.learned && auto.learnedMap.size > 0 && ` · learned limits for ${auto.learnedMap.size} label(s)`}
          </p>
          {visible.length === 0 && below > 0 && (
            <button
              onClick={() => {
                // Lower the slider just enough to show the AI's (up to) 5 best guesses.
                const top = auto.suggestions.map((x) => x.score).sort((a, b) => b - a);
                auto.setThreshold(Math.max(0.01, Math.floor(top[Math.min(4, top.length - 1)] * 100) / 100));
              }}
              className="mt-2 w-full rounded border border-indigo-300 px-2 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-50"
            >
              Show the AI&apos;s best guesses anyway
            </button>
          )}

          {visible.length > 0 && (
            <>
              <div className="mt-2 flex gap-1">
                <button
                  onClick={() => props.onAccept(visible, false)}
                  className="flex-1 rounded bg-emerald-600 px-2 py-1 text-xs font-medium text-white hover:bg-emerald-700"
                >
                  Accept all ({visible.length})
                </button>
                <button
                  onClick={() => props.onReject(visible)}
                  className="flex-1 rounded border border-slate-300 px-2 py-1 text-xs hover:bg-slate-50"
                >
                  Reject all
                </button>
              </div>
              <ul className="mt-2 max-h-48 space-y-0.5 overflow-auto">
                {visible.map((s) => {
                  const l = props.labels.get(s.label_id);
                  const sel = s.id === auto.selectedId;
                  return (
                    <li
                      key={s.id}
                      className={`flex items-center gap-2 rounded px-1.5 py-0.5 text-xs ${sel ? "bg-indigo-50 ring-1 ring-indigo-300" : "hover:bg-slate-50"}`}
                    >
                      <button className="flex min-w-0 flex-1 items-center gap-1.5 text-left" onClick={() => auto.setSelectedId(s.id)}>
                        <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: l?.color }} />
                        <span className="truncate">{l?.name}</span>
                        <span className="ml-auto tabular-nums text-slate-500">{s.score.toFixed(2)}</span>
                      </button>
                      <button onClick={() => props.onAccept([s], false)} className="text-emerald-700 hover:text-emerald-900" title="Accept as box (Enter)">
                        ✓
                      </button>
                      <button onClick={() => props.onAccept([s], true)} className="text-indigo-700 hover:text-indigo-900" title="Accept as mask, refined with SAM (Shift+Enter)">
                        ◪
                      </button>
                      <button onClick={() => props.onReject([s])} className="text-slate-400 hover:text-red-600" title="Reject (Delete)">
                        ✕
                      </button>
                    </li>
                  );
                })}
              </ul>
              <p className="mt-1 text-[11px] text-slate-400">Enter accept · Shift+Enter as mask · Del reject · Tab next</p>
            </>
          )}
        </>
      )}

      <details className="mt-3 border-t border-slate-200 pt-2 text-xs text-slate-600">
        <summary className="cursor-pointer select-none text-slate-500 hover:text-slate-800">More options</summary>
        <div className="mt-2 space-y-1.5">
          <div className="flex flex-wrap gap-1">
            <button
              onClick={() => props.onRun("examples")}
              disabled={auto.busy}
              className="rounded border border-indigo-300 px-2 py-0.5 font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
              title="Find more objects like the ones you already drew in other images of this project (E). Best for things that are hard to name."
            >
              Like my drawn examples (E)
            </button>
            {auto.projectModel && (
              <button
                onClick={() => props.onRun("combined")}
                disabled={auto.busy}
                className="rounded border border-emerald-300 px-2 py-0.5 font-medium text-emerald-700 hover:bg-emerald-50 disabled:opacity-50"
                title="The detector trained on this project's finished images (project → Settings) finds the labels it learned from at least 5 examples; all other labels are found by name"
              >
                Use project model
              </button>
            )}
          </div>
          <label className="flex items-center gap-1" title="Also search 4 zoomed-in parts of the image: finds small objects, about 5x slower">
            <input type="checkbox" checked={auto.tiles} onChange={(e) => auto.setTiles(e.target.checked)} />
            Look for small objects (slower)
          </label>
          <label
            className="flex items-center gap-1"
            title="Also look for common objects (car, truck, chair…) without showing them, so a car is not suggested as your label 'bus'. On by default when most of your labels are everyday objects; off for unusual labels, where it can hide real objects."
          >
            <input
              type="checkbox"
              checked={auto.background ?? auto.lastRun?.background ?? false}
              onChange={(e) => auto.setBackground(e.target.checked)}
            />
            Ignore objects I have no label for{auto.background === null ? " (auto)" : ""}
          </label>
          <label
            className="flex items-center gap-1"
            title="Use a confidence threshold per label, learned from your accept/reject decisions (needs about 20 decisions per label)"
          >
            <input type="checkbox" checked={auto.learned} onChange={(e) => auto.setLearned(e.target.checked)} />
            Learn how sure the AI must be, per label ({auto.learnedMap.size})
          </label>
        </div>
      </details>
    </section>
  );
}
