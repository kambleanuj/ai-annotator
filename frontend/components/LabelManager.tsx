"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Alert from "@/components/Alert";
import { api, type ApiError } from "@/lib/api";
import type { Label, LabelImportResult } from "@/lib/types";

/**
 * Manage one project's labels: add, rename, recolor, delete, reorder,
 * import (JSON/TXT) and export. Labels 1–9 get keyboard shortcuts in the editor.
 */
export default function LabelManager({ projectId, onChange }: { projectId: number; onChange?: () => void }) {
  const [labels, setLabels] = useState<Label[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [newName, setNewName] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const base = `/api/projects/${projectId}/labels`;

  const load = useCallback(async () => {
    try {
      setLabels(await api.get<Label[]>(base));
    } catch (e) {
      setError((e as Error).message);
    }
  }, [base]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial data load
    load();
  }, [load]);

  /** Run a mutation, then reload; show the server's message on failure. Returns success. */
  async function run(action: () => Promise<unknown>): Promise<boolean> {
    setError(null);
    let ok = true;
    try {
      await action();
      onChange?.();
    } catch (e) {
      setError((e as Error).message);
      ok = false;
    }
    await load();
    return ok;
  }

  async function add(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim()) return;
    if (await run(() => api.post(base, { name: newName.trim() }))) setNewName("");
  }

  function move(index: number, delta: number) {
    if (!labels) return;
    const ids = labels.map((l) => l.id);
    const [id] = ids.splice(index, 1);
    ids.splice(index + delta, 0, id);
    run(() => api.put(`${base}/order`, { label_ids: ids }));
  }

  /** Delete a label; if annotations use it, the server answers 409 and we ask again. */
  async function deleteLabel(l: Label) {
    if (!window.confirm(`Delete label "${l.name}"?`)) return;
    setError(null);
    try {
      await api.delete(`/api/labels/${l.id}`);
    } catch (e) {
      const err = e as ApiError;
      if (err.status !== 409) {
        setError(err.message);
      } else if (window.confirm(`${err.message}\n\nThis permanently deletes those annotations.`)) {
        await run(() => api.delete(`/api/labels/${l.id}?force=true`));
        return;
      }
    }
    onChange?.();
    await load();
  }

  async function importFile(file: File) {
    const form = new FormData();
    form.append("file", file);
    await run(async () => {
      const res = await api.post<LabelImportResult>(`${base}/import`, form);
      setNotice(
        `Imported ${res.created.length} label(s)` +
          (res.skipped.length ? `; skipped ${res.skipped.length} existing/invalid: ${res.skipped.join(", ")}` : "."),
      );
    });
  }

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <form onSubmit={add} className="flex gap-2">
          <input
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="New label name"
            maxLength={100}
            className="w-56 rounded border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
          />
          <button
            disabled={!newName.trim()}
            className="rounded bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            Add label
          </button>
        </form>
        <div className="flex gap-2 text-sm">
          <input
            ref={fileInput}
            type="file"
            accept=".json,.txt,application/json,text/plain"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) importFile(f);
              e.target.value = "";
            }}
          />
          <button onClick={() => fileInput.current?.click()} className="rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-50">
            Import…
          </button>
          <a href={`${base}/export?format=json`} download className="rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-50">
            Export JSON
          </a>
          <a href={`${base}/export?format=txt`} download className="rounded border border-slate-300 px-3 py-1.5 hover:bg-slate-50">
            Export TXT
          </a>
        </div>
      </div>

      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}
      {notice && (
        <Alert kind="success" onClose={() => setNotice(null)}>
          {notice}
        </Alert>
      )}

      {labels === null && <p className="text-sm text-slate-500">Loading labels…</p>}
      {labels?.length === 0 && (
        <p className="rounded border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-600">
          No labels yet. Add the classes you want to annotate (e.g. the objects in your images), or import a list
          (JSON, or a text file with one name per line).
        </p>
      )}

      {labels && labels.length > 0 && (
        <ul className="divide-y divide-slate-100 rounded-lg border border-slate-200 bg-white">
          {labels.map((l, i) => (
            <LabelRow
              // Re-mount when the server's version changes so local edit state resets.
              key={`${l.id}:${l.name}:${l.color}:${l.synonyms.join("|")}`}
              label={l}
              index={i}
              isLast={i === labels.length - 1}
              onRename={(name) => run(() => api.patch(`/api/labels/${l.id}`, { name }))}
              onRecolor={(color) => run(() => api.patch(`/api/labels/${l.id}`, { color }))}
              onSynonyms={(synonyms) => run(() => api.patch(`/api/labels/${l.id}`, { synonyms }))}
              onMove={(d) => move(i, d)}
              onDelete={() => void deleteLabel(l)}
            />
          ))}
        </ul>
      )}
      <p className="text-xs text-slate-500">Tip: in the editor, keys 1–9 select the first nine labels.</p>
    </section>
  );
}

function LabelRow({
  label,
  index,
  isLast,
  onRename,
  onRecolor,
  onSynonyms,
  onMove,
  onDelete,
}: {
  label: Label;
  index: number;
  isLast: boolean;
  onRename: (name: string) => void;
  onRecolor: (color: string) => void;
  onSynonyms: (synonyms: string[]) => void;
  onMove: (delta: number) => void;
  onDelete: () => void;
}) {
  const [name, setName] = useState(label.name);
  // The color picker fires on every mouse move; save only when it closes.
  const [color, setColor] = useState(label.color);
  const [synonyms, setSynonyms] = useState(label.synonyms.join(", "));

  function commitSynonyms() {
    const list = synonyms.split(",").map((x) => x.trim()).filter(Boolean);
    if (list.join("|") !== label.synonyms.join("|")) onSynonyms(list);
  }

  function commitName() {
    const trimmed = name.trim();
    if (!trimmed) setName(label.name);
    else if (trimmed !== label.name) onRename(trimmed);
  }

  return (
    <li className="flex items-center gap-3 px-3 py-2">
      <span className="w-5 text-center font-mono text-xs text-slate-400" title="Keyboard shortcut in the editor">
        {index < 9 ? index + 1 : ""}
      </span>
      <input
        type="color"
        value={color}
        onChange={(e) => setColor(e.target.value)}
        onBlur={() => color !== label.color && onRecolor(color)}
        className="h-7 w-9 cursor-pointer rounded border border-slate-200"
        aria-label={`Color of ${label.name}`}
      />
      <input
        value={name}
        onChange={(e) => setName(e.target.value)}
        onBlur={commitName}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") setName(label.name);
        }}
        maxLength={100}
        className="flex-1 rounded border border-transparent px-2 py-1 text-sm hover:border-slate-200 focus:border-indigo-500 focus:outline-none"
        aria-label="Label name"
      />
      <input
        value={synonyms}
        onChange={(e) => setSynonyms(e.target.value)}
        onBlur={commitSynonyms}
        onKeyDown={(e) => {
          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          if (e.key === "Escape") setSynonyms(label.synonyms.join(", "));
        }}
        placeholder="also search for… (comma-separated)"
        title="Synonyms: extra words auto-label searches for this label, e.g. 'cigarette butt' for 'cigarette'"
        className="flex-1 rounded border border-transparent px-2 py-1 text-xs text-slate-600 placeholder:text-slate-400 hover:border-slate-200 focus:border-indigo-500 focus:outline-none"
        aria-label={`Synonyms of ${label.name}`}
      />
      <div className="flex gap-1 text-slate-500">
        <button disabled={index === 0} onClick={() => onMove(-1)} className="rounded px-1.5 hover:bg-slate-100 disabled:opacity-30" aria-label="Move up">
          ↑
        </button>
        <button disabled={isLast} onClick={() => onMove(1)} className="rounded px-1.5 hover:bg-slate-100 disabled:opacity-30" aria-label="Move down">
          ↓
        </button>
        <button onClick={onDelete} className="rounded px-1.5 text-red-600 hover:bg-red-50" aria-label={`Delete ${label.name}`}>
          Delete
        </button>
      </div>
    </li>
  );
}
