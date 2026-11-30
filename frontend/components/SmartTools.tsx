"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import Alert from "@/components/Alert";
import ImageGrid from "@/components/ImageGrid";
import { api } from "@/lib/api";
import { imageUrl } from "@/lib/format";
import type { CheckResult, DuplicatesResult, ImageInfo, Issue, Label, NextImage, SearchResult } from "@/lib/types";

type View =
  | { kind: "none" }
  | { kind: "search"; result: SearchResult }
  | { kind: "duplicates"; result: DuplicatesResult }
  | { kind: "check"; result: CheckResult; labels: Map<number, Label> };

const KIND_TEXT: Record<Issue["kind"], string> = {
  missed: "Possibly missed",
  wrong_label: "Label may be wrong",
  loose_box: "Box may not fit",
};

/**
 * Project-level smart tools: "Label this one next", text search, near-duplicates and
 * the mistake finder. While a result is shown, it replaces the normal image grid
 * (`active` tells the parent).
 */
export default function SmartTools({
  projectId,
  assisted,
  onActive,
  onDelete,
}: {
  projectId: number;
  assisted: boolean;
  onActive: (active: boolean) => void;
  onDelete: (img: ImageInfo) => Promise<void>;
}) {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [view, setViewState] = useState<View>({ kind: "none" });
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  function setView(v: View) {
    setViewState(v);
    onActive(v.kind !== "none");
  }

  async function run<T>(what: string, f: () => Promise<T>): Promise<T | undefined> {
    setBusy(what);
    setError(null);
    setInfo(null);
    try {
      return await f();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function smartNext() {
    const r = await run("next", () => api.get<NextImage>(`/api/projects/${projectId}/next-image`));
    if (!r) return;
    if (r.image_id === null) setInfo("Every image is done.");
    else router.push(`/projects/${projectId}/images/${r.image_id}`);
  }

  async function search(e: React.FormEvent) {
    e.preventDefault();
    const q = query.trim();
    if (!q) return;
    const r = await run("search", () =>
      api.get<SearchResult>(`/api/projects/${projectId}/search?q=${encodeURIComponent(q)}&limit=48`),
    );
    if (r) setView({ kind: "search", result: r });
  }

  async function duplicates(threshold?: number) {
    const q = threshold ? `?threshold=${threshold}` : "";
    const r = await run("dups", () => api.get<DuplicatesResult>(`/api/projects/${projectId}/duplicates${q}`));
    if (r) setView({ kind: "duplicates", result: r });
  }

  async function check() {
    const r = await run("check", async () => {
      const [result, labels] = await Promise.all([
        api.get<CheckResult>(`/api/projects/${projectId}/check-labels`),
        api.get<Label[]>(`/api/projects/${projectId}/labels`),
      ]);
      return { result, labels: new Map(labels.map((l) => [l.id, l])) };
    });
    if (r) setView({ kind: "check", ...r });
  }

  const btn = "h-9 rounded border border-rule-2 bg-transparent px-3 text-[14px] hover:bg-sheet disabled:opacity-50";

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        {assisted && (
          <button
            onClick={() => void smartNext()}
            disabled={!!busy}
            className={`flex h-9 items-center gap-2.5 rounded bg-accent pl-4 pr-2.5 font-semibold text-accent-ink hover:bg-accent-text disabled:opacity-50 ${busy === "next" ? "ai-sweep" : ""}`}
            title="Opens the unfinished image the AI would learn most from: unlike what you have finished, and where the project model is unsure"
          >
            {busy === "next" ? "Choosing…" : "Label this one next →"}
            <span className="kbd">N</span>
          </button>
        )}
        <form onSubmit={search} className="flex min-w-[16rem] flex-1 gap-1">
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search images by text, e.g. ‘a car at night’"
            className="h-9 min-w-0 flex-1 rounded border border-rule-2 bg-sheet px-3 text-[14px] outline-none placeholder:text-ink-3 focus:border-ink"
            aria-label="Search images by text"
          />
          <button type="submit" disabled={!!busy || !query.trim()} className={btn}>
            {busy === "search" ? "Searching…" : "Search"}
          </button>
        </form>
        <details className="relative">
          <summary className={`${btn} flex cursor-pointer list-none items-center gap-1 select-none`}>More tools ▾</summary>
          <div className="absolute right-0 z-10 mt-1 flex w-64 flex-col gap-1 rounded border border-rule bg-sheet p-2 shadow-lg">
            <button onClick={() => void duplicates()} disabled={!!busy} className={`${btn} text-left`} title="Images that look almost the same">
              {busy === "dups" ? "Comparing…" : "Find near-duplicate images"}
            </button>
            {assisted && (
              <button onClick={() => void check()} disabled={!!busy} className={`${btn} text-left`} title="Compare your finished images with the project model">
                {busy === "check" ? "Checking…" : "Check my labels for mistakes"}
              </button>
            )}
          </div>
        </details>
      </div>
      {busy && busy !== "next" && (
        <p className="ai-sweep font-mono text-[11px] tracking-[.03em] text-ink-3">The first run computes an image fingerprint for every image (about 25 ms each); later runs are instant.</p>
      )}
      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}
      {info && <Alert kind="info" onClose={() => setInfo(null)}>{info}</Alert>}

      {view.kind !== "none" && (
        <div className="animate-rise space-y-3 rounded-md border border-rule bg-sheet p-4">
          <div className="flex items-center gap-2">
            <h3 className="text-[17px] font-semibold">
              {view.kind === "search" && `Best matches for “${view.result.query}” (of ${view.result.images} images)`}
              {view.kind === "duplicates" &&
                `${view.result.pairs.length} near-duplicate pair(s) among ${view.result.images} images`}
              {view.kind === "check" &&
                `${view.result.issues.length} possible mistake(s) in ${view.result.checked_images} finished image(s)`}
            </h3>
            <button onClick={() => setView({ kind: "none" })} className="ml-auto text-sm text-accent-text hover:underline">
              Back to all images
            </button>
          </div>

          {view.kind === "search" && <ImageGrid images={view.result.hits.map((h) => h.image)} filter={null} onDelete={(img) => void onDelete(img)} />}

          {view.kind === "duplicates" && (
            <div className="flex items-center gap-1 text-xs text-slate-600">
              How similar:
              {([["strict", 0.96], ["normal", 0.92], ["loose", 0.88]] as const).map(([label, t]) => (
                <button
                  key={label}
                  onClick={() => void duplicates(t)}
                  disabled={!!busy}
                  className={`rounded-full border px-2 py-0.5 ${
                    Math.abs(view.result.threshold - t) < 1e-6 ? "border-indigo-600 bg-indigo-600 text-white" : "border-slate-300 bg-white"
                  }`}
                  title={`CLIP similarity ≥ ${t}`}
                >
                  {label}
                </button>
              ))}
              <span className="ml-1">Looser finds more edited copies, but also more images that are only alike.</span>
            </div>
          )}
          {view.kind === "duplicates" &&
            (view.result.pairs.length === 0 ? (
              <p className="text-sm text-slate-600">No images look almost the same (similarity ≥ {view.result.threshold}).</p>
            ) : (
              <ul className="space-y-2">
                {view.result.pairs.map((p) => (
                  <li key={`${p.a.id}-${p.b.id}`} className="flex flex-wrap items-center gap-3 rounded border border-slate-200 bg-white p-2">
                    <Thumb img={p.a} />
                    <Thumb img={p.b} />
                    <span className="text-sm text-slate-700">
                      similarity <b className="tabular-nums">{p.similarity.toFixed(3)}</b>
                    </span>
                    <button
                      onClick={async () => {
                        await onDelete(p.b);
                        setView({ kind: "duplicates", result: { ...view.result, pairs: view.result.pairs.filter((x) => x.b.id !== p.b.id && x.a.id !== p.b.id) } });
                      }}
                      className="ml-auto rounded border border-red-300 px-2 py-1 text-xs text-red-700 hover:bg-red-50"
                    >
                      Delete the second
                    </button>
                  </li>
                ))}
              </ul>
            ))}

          {view.kind === "check" && <IssueList result={view.result} labels={view.labels} projectId={projectId} />}
        </div>
      )}
    </div>
  );
}

function Thumb({ img }: { img: ImageInfo }) {
  return (
    <Link href={`/projects/${img.project_id}/images/${img.id}`} className="flex items-center gap-2" title={img.original_filename}>
      {/* eslint-disable-next-line @next/next/no-img-element -- thumbnails come from our API */}
      <img src={imageUrl(img, "thumb")} alt={img.original_filename} className="h-16 w-16 rounded bg-slate-800 object-contain" />
      <span className="max-w-[10rem] truncate text-xs text-slate-600">{img.original_filename}</span>
    </Link>
  );
}

function IssueList({ result, labels, projectId }: { result: CheckResult; labels: Map<number, Label>; projectId: number }) {
  const name = (id: number | null) => (id === null ? "?" : labels.get(id)?.name ?? "?");
  const checked = result.checked_labels.map(name).join(", ") || "none";
  if (result.issues.length === 0)
    return <p className="text-sm text-slate-600">No likely mistakes found. Labels checked: {checked}.</p>;
  // One row per image, most confident issue first.
  const byImage = new Map<number, Issue[]>();
  for (const i of result.issues) byImage.set(i.image_id, [...(byImage.get(i.image_id) ?? []), i]);
  return (
    <>
      <p className="text-xs text-slate-600">
        The project model (trained on {result.model_images} images) confidently disagrees with these annotations. Labels
        checked: {checked} (labels with fewer than 5 training boxes are skipped). On images the model was trained on, it
        may have learned a mistake, so it finds fewer there.
      </p>
      <ul className="space-y-1.5">
        {[...byImage.entries()].map(([imageId, list]) => (
          <li key={imageId} className="flex flex-wrap items-center gap-2 rounded border border-amber-200 bg-white p-2 text-sm">
            <Link
              href={`/projects/${projectId}/images/${imageId}?check=1`}
              className="rounded bg-amber-600 px-2 py-1 text-xs font-medium text-white hover:bg-amber-700"
            >
              Open image {imageId}
            </Link>
            {list.map((i, n) => (
              <span key={n} className="rounded bg-amber-50 px-2 py-0.5 text-xs text-amber-900">
                {KIND_TEXT[i.kind]}:{" "}
                {i.kind === "wrong_label" ? `${name(i.label_id)} → ${name(i.suggested_label_id)}` : name(i.suggested_label_id)}{" "}
                <span className="tabular-nums opacity-70">{Math.round(i.score * 100)} %</span>
              </span>
            ))}
          </li>
        ))}
      </ul>
    </>
  );
}
