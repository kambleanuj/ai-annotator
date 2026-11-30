"use client";

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useState } from "react";
import Alert from "@/components/Alert";
import EffortPanel from "@/components/EffortPanel";
import ExportPanel from "@/components/ExportPanel";
import ImageGrid from "@/components/ImageGrid";
import ImageUploader from "@/components/ImageUploader";
import LabelManager from "@/components/LabelManager";
import ProjectModelPanel from "@/components/ProjectModelPanel";
import SmartTools from "@/components/SmartTools";
import { api } from "@/lib/api";
import { STATUS_LABEL } from "@/lib/format";
import {
  IMAGE_STATUSES,
  type AnnotationMode,
  type ImageInfo,
  type ImagePage,
  type ImageStatus,
  type Project,
} from "@/lib/types";

const PAGE_SIZE = 200;
type Tab = "images" | "labels" | "export" | "settings";

export default function ProjectPageWrapper() {
  // useSearchParams needs a Suspense boundary in the App Router.
  return (
    <Suspense fallback={<p className="text-slate-500">Loading…</p>}>
      <ProjectPage />
    </Suspense>
  );
}

function ProjectPage() {
  const projectId = Number(useParams<{ id: string }>().id);
  const search = useSearchParams();
  const router = useRouter();
  const tab = (search.get("tab") as Tab) || "images";
  const statusParam = search.get("status");
  const filter = IMAGE_STATUSES.includes(statusParam as ImageStatus) ? (statusParam as ImageStatus) : null;

  const [project, setProject] = useState<Project | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadProject = useCallback(async () => {
    try {
      setProject(await api.get<Project>(`/api/projects/${projectId}`));
    } catch (e) {
      if ((e as { status?: number }).status === 404) setNotFound(true);
      else setError((e as Error).message);
    }
  }, [projectId]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial data load
    loadProject();
  }, [loadProject]);

  function setQuery(changes: Record<string, string | null>) {
    const q = new URLSearchParams(search.toString());
    for (const [k, v] of Object.entries(changes)) {
      if (v === null) q.delete(k);
      else q.set(k, v);
    }
    router.replace(`/projects/${projectId}?${q.toString()}`, { scroll: false });
  }

  if (notFound)
    return (
      <Alert>
        Project not found.{" "}
        <Link href="/" className="underline">
          Back to projects
        </Link>
      </Alert>
    );

  return (
    <div className="flex flex-col gap-7">
      <div className="flex flex-col gap-2.5">
        <div className="flex items-center gap-2 font-mono text-[11px] tracking-[.08em] text-ink-3">
          <Link href="/" className="hover:text-accent-text">
            PROJECTS
          </Link>
          <span className="text-rule-2">/</span>
          <span>
            PROJECT {String(projectId).padStart(4, "0")} ▸ {project ? project.annotation_mode.toUpperCase() : "…"}
          </span>
        </div>
        <h1 className="text-[44px] font-semibold leading-none tracking-[-.025em]">{project?.name ?? "…"}</h1>
        {project?.description && <p className="text-ink-2">{project.description}</p>}
      </div>

      {project && project.image_count > 0 && <ProgressStrip project={project} />}

      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}

      <nav role="tablist" className="flex gap-1 border-b border-rule">
        {(["images", "labels", "export", "settings"] as Tab[]).map((t) => (
          <button
            key={t}
            role="tab"
            aria-selected={tab === t}
            onClick={() => setQuery({ tab: t === "images" ? null : t })}
            className={`-mb-px flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-[14px] font-medium capitalize transition-colors ${
              tab === t ? "border-accent text-ink" : "border-transparent text-ink-2 hover:text-ink"
            }`}
          >
            {t}
            {t === "images" && project && <span className="font-mono text-[11px] text-ink-3">{project.image_count}</span>}
            {t === "labels" && project && <span className="font-mono text-[11px] text-ink-3">{project.label_count}</span>}
          </button>
        ))}
      </nav>

      {tab === "images" && (
        <ImagesTab
          projectId={projectId}
          filter={filter}
          hasLabels={(project?.label_count ?? 0) > 0}
          assisted={project?.annotation_mode !== "manual"}
          onFilter={(s) => setQuery({ status: s })}
          onChanged={loadProject}
        />
      )}
      {tab === "labels" && <LabelManager projectId={projectId} onChange={loadProject} />}
      {tab === "export" && (
        <div className="space-y-8">
          <ExportPanel projectId={projectId} />
          <EffortPanel projectId={projectId} />
        </div>
      )}
      {tab === "settings" && project && (
        <SettingsTab project={project} onSaved={loadProject} onDeleted={() => router.push("/")} />
      )}
    </div>
  );
}

/** The whole project as one film strip: one cell per image (up to 120), developed / sepia / dark. */
function ProgressStrip({ project: p }: { project: Project }) {
  const total = p.image_count;
  const cells = Math.min(total, 120);
  const done = Math.round((p.status_counts.done / total) * cells);
  const prog = Math.round((p.status_counts.in_progress / total) * cells);
  const pct = Math.round((p.status_counts.done / total) * 100);
  const key = (c: string, label: string, n: number) => (
    <span className="flex items-center gap-[7px]">
      <span className={`h-2.5 w-2.5 shadow-[0_0_0_2px_var(--strip)] ${c}`} />
      {label} {n}
    </span>
  );
  return (
    <div className="flex flex-col gap-2.5">
      <div className="sprockets flex gap-0.5 px-1.5 py-3" aria-hidden>
        {Array.from({ length: cells }, (_, i) => (
          <span
            key={i}
            className={`h-5 flex-1 transition-colors duration-500 ${
              i < done ? "bg-strip-ink" : i < done + prog ? "bg-[#b07d1c]" : "bg-[#3a3630]"
            }`}
          />
        ))}
      </div>
      <div className="flex flex-wrap gap-x-[22px] gap-y-1 font-mono text-xs text-ink-2">
        {key("bg-strip-ink", "DONE", p.status_counts.done)}
        {key("bg-[#b07d1c]", "IN PROGRESS", p.status_counts.in_progress)}
        {key("bg-[#3a3630]", "TO DO", p.status_counts.unlabeled)}
        <span className="flex-1" />
        <span>{pct}% DEVELOPED</span>
      </div>
    </div>
  );
}

function ImagesTab({
  projectId,
  filter,
  hasLabels,
  assisted,
  onFilter,
  onChanged,
}: {
  projectId: number;
  filter: ImageStatus | null;
  hasLabels: boolean;
  assisted: boolean;
  onFilter: (s: ImageStatus | null) => void;
  onChanged: () => void;
}) {
  const [page, setPage] = useState<ImagePage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [smartView, setSmartView] = useState(false); // a search / duplicates / mistakes result replaces the grid

  const load = useCallback(
    async (offset = 0) => {
      try {
        const q = new URLSearchParams({
          offset: String(offset),
          limit: String(PAGE_SIZE),
        });
        if (filter) q.set("status", filter);
        const res = await api.get<ImagePage>(`/api/projects/${projectId}/images?${q}`);
        // offset > 0 => "Load more": append to the existing list
        setPage((prev) => (offset > 0 && prev ? { ...res, items: [...prev.items, ...res.items] } : res));
      } catch (e) {
        setError((e as Error).message);
      }
    },
    [projectId, filter],
  );

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- (re)load when the filter changes
    load();
  }, [load]);

  async function remove(img: ImageInfo) {
    if (!window.confirm(`Delete "${img.original_filename}" and its annotations? This cannot be undone.`)) return;
    try {
      await api.delete(`/api/images/${img.id}`);
    } catch (e) {
      setError((e as Error).message);
    }
    load();
    onChanged();
  }

  const counts = page?.counts;
  const all = counts ? counts.unlabeled + counts.in_progress + counts.done : 0;

  return (
    <div className="flex flex-col gap-[18px]">
      {!hasLabels && (
        <Alert kind="info">
          This project has no labels yet. Add them in the <b>Labels</b> tab before annotating.
        </Alert>
      )}
      {counts && counts.done === 0 && <HowItWorks hasLabels={hasLabels} hasImages={all > 0} assisted={assisted} />}
      <ImageUploader
        projectId={projectId}
        onUploaded={() => {
          load();
          onChanged();
        }}
      />
      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}

      <SmartTools projectId={projectId} assisted={assisted} onActive={setSmartView} onDelete={remove} />

      {!smartView && (
        <>
          <div className="flex flex-wrap items-center gap-1.5">
            <FilterChip active={filter === null} onClick={() => onFilter(null)} count={all}>
              All
            </FilterChip>
            {IMAGE_STATUSES.map((s) => (
              <FilterChip key={s} active={filter === s} onClick={() => onFilter(s)} count={counts?.[s] ?? 0}>
                {s === "unlabeled" ? "To do" : STATUS_LABEL[s]}
              </FilterChip>
            ))}
            <span className="flex-1" />
            {page && (
              <span className="font-mono text-[11.5px] text-ink-3">
                SHOWING {page.items.length} OF {page.total}
              </span>
            )}
          </div>

          {page === null && !error && <p className="text-sm text-slate-500">Loading images…</p>}
          {page?.items.length === 0 && (
            <p className="sprockets px-8 py-12 text-center font-mono text-xs tracking-[.06em] text-strip-ink-2">
              {filter ? `No ${STATUS_LABEL[filter].toLowerCase()} images.` : "No images yet. Upload some above."}
            </p>
          )}
          {page && page.items.length > 0 && <ImageGrid images={page.items} filter={filter} onDelete={remove} />}
          {page && page.items.length < page.total && (
            <button
              onClick={() => load(page.items.length)}
              className="self-start rounded border border-rule-2 px-4 py-2 text-sm hover:bg-sheet"
            >
              Show more · {page.total - page.items.length} left
            </button>
          )}
        </>
      )}
    </div>
  );
}

function FilterChip({
  active,
  onClick,
  count,
  children,
}: {
  active: boolean;
  onClick: () => void;
  count: number;
  children: React.ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={`flex h-8 items-center gap-2 rounded border px-3 text-[14px] transition-colors ${
        active ? "border-ink bg-ink text-paper" : "border-rule-2 bg-transparent text-ink hover:bg-sheet"
      }`}
    >
      {children}
      <span className="font-mono text-[11.5px] opacity-75">{count}</span>
    </button>
  );
}

function SettingsTab({
  project,
  onSaved,
  onDeleted,
}: {
  project: Project;
  onSaved: () => void;
  onDeleted: () => void;
}) {
  const [name, setName] = useState(project.name);
  const [description, setDescription] = useState(project.description ?? "");
  const [msg, setMsg] = useState<{
    kind: "error" | "success";
    text: string;
  } | null>(null);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    try {
      await api.patch(`/api/projects/${project.id}`, { name, description });
      setMsg({ kind: "success", text: "Saved." });
      onSaved();
    } catch (err) {
      setMsg({ kind: "error", text: (err as Error).message });
    }
  }

  async function setMode(mode: AnnotationMode) {
    try {
      await api.patch(`/api/projects/${project.id}`, { annotation_mode: mode });
      setMsg({
        kind: "success",
        text: mode === "manual" ? "Manual mode: AI tools are off." : "Assisted mode: AI tools are on.",
      });
      onSaved();
    } catch (err) {
      setMsg({ kind: "error", text: (err as Error).message });
    }
  }

  async function remove() {
    const ok = window.confirm(
      `Delete project "${project.name}" with ${project.image_count} image(s) and all annotations? This cannot be undone.`,
    );
    if (!ok) return;
    try {
      await api.delete(`/api/projects/${project.id}`);
      onDeleted();
    } catch (err) {
      setMsg({ kind: "error", text: (err as Error).message });
    }
  }

  return (
    <div className="max-w-xl space-y-8">
      <form onSubmit={save} className="space-y-3">
        <label className="block text-sm">
          <span className="font-medium">Name</span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={200}
            className="mt-1 w-full rounded border border-slate-300 px-3 py-1.5"
          />
        </label>
        <label className="block text-sm">
          <span className="font-medium">Description</span>
          <textarea
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            rows={3}
            maxLength={5000}
            className="mt-1 w-full rounded border border-slate-300 px-3 py-1.5"
          />
        </label>
        <button
          disabled={!name.trim()}
          className="rounded bg-indigo-600 px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
        >
          Save
        </button>
        {msg && (
          <Alert kind={msg.kind} onClose={() => setMsg(null)}>
            {msg.text}
          </Alert>
        )}
      </form>

      <fieldset className="space-y-2">
        <legend className="text-sm font-medium">Annotation mode</legend>
        {(
          [
            ["assisted", "Assisted", "Smart tool (SAM click-to-segment) and auto-label are available."],
            [
              "manual",
              "Manual",
              "All AI tools are hidden and refused by the server. Use it as the baseline when measuring how much effort the AI saves.",
            ],
          ] as [AnnotationMode, string, string][]
        ).map(([value, title, desc]) => (
          <label
            key={value}
            className="flex cursor-pointer gap-2 rounded border border-slate-200 bg-white p-3 text-sm has-[:checked]:border-indigo-400 has-[:checked]:bg-indigo-50"
          >
            <input
              type="radio"
              name="mode"
              checked={project.annotation_mode === value}
              onChange={() => void setMode(value)}
              className="mt-0.5"
            />
            <span>
              <span className="font-medium">{title}</span>
              <span className="block text-slate-600">{desc}</span>
            </span>
          </label>
        ))}
        <p className="text-xs text-slate-500">
          Every editing session records the mode it ran in (see Export → Interaction log).
        </p>
      </fieldset>

      <ProjectModelPanel projectId={project.id} />

      <div className="rounded-lg border border-red-200 bg-red-50 p-4">
        <h3 className="font-medium text-red-800">Delete project</h3>
        <p className="mt-1 text-sm text-red-700">
          Permanently deletes all images, labels and annotations of this project.
        </p>
        <button
          onClick={remove}
          className="mt-3 rounded bg-red-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-red-700"
        >
          Delete project
        </button>
      </div>
    </div>
  );
}

/** Four plain steps, shown until the first image is done. */
function HowItWorks({ hasLabels, hasImages, assisted }: { hasLabels: boolean; hasImages: boolean; assisted: boolean }) {
  const steps = [
    { done: hasLabels, title: "Add labels", text: "In the Labels tab: the names of what you want to mark, e.g. car, person." },
    { done: hasImages, title: "Upload images", text: "Drop photos or a zip below." },
    {
      done: false,
      title: "Mark the objects",
      text: assisted
        ? "Click an image, press A: the AI suggests boxes. Keep the good ones, draw what it missed."
        : "Click an image and draw boxes (B) or polygons (P).",
    },
    { done: false, title: "Mark done & export", text: "Press D when an image is finished. Export in the Export tab." },
  ];
  return (
    <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4" aria-label="How it works">
      {steps.map((st, i) => (
        <li key={st.title} className={`rounded border p-3 ${st.done ? "border-rule bg-transparent opacity-60" : "border-rule-2 bg-sheet"}`}>
          <div className="flex items-center gap-2 font-semibold">
            <span className={`flex h-5 w-5 items-center justify-center rounded-full font-mono text-[11px] ${st.done ? "bg-ok text-white" : "bg-ink text-paper"}`}>
              {st.done ? "✓" : i + 1}
            </span>
            {st.title}
          </div>
          <p className="mt-1 text-[13px] leading-snug text-ink-2">{st.text}</p>
        </li>
      ))}
    </ol>
  );
}
