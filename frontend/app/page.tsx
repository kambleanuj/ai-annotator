"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import Alert from "@/components/Alert";
import { api } from "@/lib/api";
import { imageUrl } from "@/lib/format";
import type { ImageInfo, ImagePage, Project } from "@/lib/types";

/** Home page: list of projects with progress; create / rename / delete. */
export default function ProjectsPage() {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setProjects(await api.get<Project[]>("/api/projects"));
    } catch (e) {
      setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial data load
    load();
  }, [load]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div className="flex flex-col gap-2.5">
          <h1 className="text-[44px] font-semibold leading-none tracking-[-.025em]">Projects</h1>
          <span className="font-mono text-xs text-ink-3">
            {projects
              ? `${projects.length} PROJECT${projects.length === 1 ? "" : "S"} · ${projects.reduce((n, p) => n + p.image_count, 0)} FRAMES · ${projects.reduce((n, p) => n + p.status_counts.done, 0)} DONE`
              : "EACH PROJECT HAS ITS OWN IMAGES AND LABEL SET"}
          </span>
        </div>
        <NewProjectForm onCreated={load} onError={setError} />
      </div>

      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}

      {projects === null && !error && <p className="text-slate-500">Loading projects…</p>}

      {projects?.length === 0 && (
        <div className="crop-marks animate-rise flex flex-col items-center gap-7 border border-rule bg-sheet px-8 pb-16 pt-[72px] text-center">
          <div className="sprockets grid w-[min(440px,100%)] grid-cols-6 gap-[5px] p-3">
            {Array.from({ length: 6 }, (_, i) => (
              <span key={i} className="aspect-[3/2] bg-white/5" />
            ))}
          </div>
          <div className="flex flex-col items-center gap-2.5">
            <h2 className="text-[32px] font-semibold tracking-[-.02em]">The light table is empty</h2>
            <p className="max-w-[440px] text-[15px] leading-normal text-ink-2">
              Make a project, drop in your images, and label them here. When you&apos;re done, export the labels for
              training.
            </p>
          </div>
          <div className="flex flex-wrap justify-center gap-9 font-mono text-[11.5px] tracking-[.05em] text-ink-3">
            <span>01 ▸ NAME IT, LIST YOUR LABELS</span>
            <span>02 ▸ ADD IMAGES OR A ZIP</span>
            <span>03 ▸ LABEL, THEN EXPORT</span>
          </div>
        </div>
      )}

      <ul className="grid gap-6 [grid-template-columns:repeat(auto-fill,minmax(min(360px,100%),1fr))]">
        {projects?.map((p) => (
          <ProjectCard key={p.id} project={p} onChanged={load} onError={setError} />
        ))}
      </ul>
    </div>
  );
}

function NewProjectForm({ onCreated, onError }: { onCreated: () => void; onError: (m: string) => void }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    try {
      await api.post("/api/projects", { name: name.trim() });
      setName("");
      onCreated();
    } catch (err) {
      onError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="flex gap-2">
      <input
        value={name}
        onChange={(e) => setName(e.target.value)}
        placeholder="New project name, e.g. Kitchen objects"
        maxLength={200}
        className="h-10 w-72 rounded border border-rule-2 bg-sheet px-3 text-sm outline-none placeholder:text-ink-3 focus:border-ink"
      />
      <button
        disabled={busy || !name.trim()}
        className="h-10 rounded bg-accent px-4 font-semibold text-accent-ink hover:bg-accent-text disabled:opacity-50"
      >
        {busy ? "Creating…" : "New project"}
      </button>
    </form>
  );
}

function ProjectCard({
  project: p,
  onChanged,
  onError,
}: {
  project: Project;
  onChanged: () => void;
  onError: (m: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(p.name);
  const done = p.status_counts.done;
  const pct = p.image_count ? Math.round((done / p.image_count) * 100) : 0;


  async function rename(e: React.FormEvent) {
    e.preventDefault();
    try {
      await api.patch(`/api/projects/${p.id}`, { name });
      setEditing(false);
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    }
  }

  async function remove() {
    const ok = window.confirm(
      `Delete project "${p.name}"?\n\nThis permanently deletes its ${p.image_count} image(s), ` +
        `${p.label_count} label(s) and all annotations. This cannot be undone.`,
    );
    if (!ok) return;
    try {
      await api.delete(`/api/projects/${p.id}`);
      onChanged();
    } catch (err) {
      onError((err as Error).message);
    }
  }

  return (
    <li className="group flex flex-col overflow-hidden rounded-md border border-rule bg-sheet transition-[border-color,transform] duration-150 hover:-translate-y-0.5 hover:border-ink-3">
      <Link href={`/projects/${p.id}`} className="sprockets flex flex-col gap-[7px] px-3 pb-3 pt-3.5" tabIndex={-1}>
        <div className="flex justify-between font-mono text-[10px] tracking-[.06em] text-strip-ink-2">
          <span>
            ▸ {String(p.id).padStart(4, "0")} {p.name.toUpperCase().replace(/\s+/g, "-").slice(0, 24)}
          </span>
          <span>{p.image_count} FRAMES</span>
        </div>
        <FilmStrip project={p} />
      </Link>
      <div className="flex flex-1 flex-col gap-3 px-[18px] pb-[18px] pt-4">
        <div className="flex items-baseline justify-between gap-3">
          {editing ? (
            <form onSubmit={rename} className="flex flex-1 gap-2">
              <input
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => e.key === "Escape" && (setEditing(false), setName(p.name))}
                maxLength={200}
                className="flex-1 rounded border border-rule-2 bg-paper px-2 py-1 text-sm"
              />
              <button disabled={!name.trim()} className="rounded bg-accent px-2 text-sm text-accent-ink disabled:opacity-50">
                Save
              </button>
            </form>
          ) : (
            <Link href={`/projects/${p.id}`} className="min-w-0 flex-1 truncate text-[21px] font-semibold tracking-[-.01em] hover:text-accent-text">
              {p.name}
            </Link>
          )}
          <span className="whitespace-nowrap font-mono text-[10.5px] tracking-[.06em] text-ink-3">
            {p.annotation_mode.toUpperCase()}
          </span>
        </div>
        {p.description && <p className="line-clamp-2 text-[13.5px] leading-[1.45] text-ink-2">{p.description}</p>}

        <ProgressCells project={p} />
        <div className="flex flex-wrap justify-between gap-2.5 font-mono text-[11.5px] text-ink-2">
          <span>
            <span className="font-medium text-ink">{done}</span> / {p.image_count} DONE · {pct}%
          </span>
          <span className="text-ink-3">
            {p.status_counts.in_progress} IN PROGRESS · {p.label_count} LABELS
          </span>
        </div>

        <div className="mt-auto flex gap-4 border-t border-rule pt-3 text-[13px]">
          <Link href={`/projects/${p.id}`} className="font-semibold text-accent-text hover:underline">
            Open →
          </Link>
          <button onClick={() => setEditing(true)} className="text-ink-2 hover:underline">
            Rename
          </button>
          <button onClick={remove} className="ml-auto text-err hover:underline">
            Delete
          </button>
        </div>
      </div>
    </li>
  );
}

/** First six frames of the project, as on a contact strip (empty frames if there are fewer). */
function FilmStrip({ project: p }: { project: Project }) {
  const [frames, setFrames] = useState<ImageInfo[]>([]);
  useEffect(() => {
    if (!p.image_count) return;
    let cancelled = false;
    api
      .get<ImagePage>(`/api/projects/${p.id}/images?offset=0&limit=6`)
      .then((r) => !cancelled && setFrames(r.items))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [p.id, p.image_count]);

  if (!p.image_count)
    return (
      <>
        <div className="grid grid-cols-6 gap-1">
          {Array.from({ length: 6 }, (_, i) => (
            <span key={i} className="aspect-[3/2] bg-white/5" />
          ))}
        </div>
        <span className="py-0.5 text-center font-mono text-[10px] tracking-[.06em] text-strip-ink-2">
          NO FRAMES YET · DROP IMAGES TO START
        </span>
      </>
    );
  return (
    <div className="grid grid-cols-6 gap-1">
      {Array.from({ length: 6 }, (_, i) => {
        const f = frames[i];
        return (
          <span key={i} className="relative block aspect-[3/2] overflow-hidden bg-white/5">
            {f && (
              // eslint-disable-next-line @next/next/no-img-element -- thumbnails come from our API
              <img
                src={imageUrl(f, "thumb")}
                alt=""
                className={`h-full w-full object-cover ${f.status === "done" ? "" : "[filter:invert(1)_sepia(.55)_brightness(.7)]"}`}
              />
            )}
          </span>
        );
      })}
    </div>
  );
}

/** Progress as a strip of frames: developed (done), sepia (in progress), dark (to do). */
function ProgressCells({ project: p }: { project: Project }) {
  const n = Math.max(p.image_count, 1);
  const cells = 40;
  const done = Math.round((p.status_counts.done / n) * cells);
  const prog = Math.round((p.status_counts.in_progress / n) * cells);
  return (
    <div className="flex gap-0.5 bg-strip p-1" aria-hidden>
      {Array.from({ length: cells }, (_, i) => (
        <span
          key={i}
          className={`h-2.5 flex-1 ${
            !p.image_count ? "bg-white/5" : i < done ? "bg-strip-ink" : i < done + prog ? "bg-[#b07d1c]" : "bg-[#3a3630]"
          }`}
        />
      ))}
    </div>
  );
}
