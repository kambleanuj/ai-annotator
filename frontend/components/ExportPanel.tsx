"use client";

import { useEffect, useState } from "react";
import Alert from "@/components/Alert";
import { api } from "@/lib/api";

type Format = "coco" | "yolo_det" | "yolo_seg" | "voc";
type Summary = { images: number; annotations: number; boxes: number; polygons: number; labels: number };

const FORMATS: { id: Format; title: string; desc: string; files: string }[] = [
  {
    id: "coco",
    title: "COCO JSON",
    desc: "Boxes and polygons in one JSON file. Used by Detectron2, MMDetection and pycocotools.",
    files: "annotations.json · images/",
  },
  {
    id: "yolo_det",
    title: "YOLO detection",
    desc: "One .txt per image with normalised boxes, plus data.yaml for Ultralytics YOLO.",
    files: "labels/train/*.txt · images/train/ · data.yaml",
  },
  {
    id: "yolo_seg",
    title: "YOLO segmentation",
    desc: "One .txt per image with normalised polygons, plus data.yaml (Ultralytics -seg models).",
    files: "labels/train/*.txt · images/train/ · data.yaml",
  },
  {
    id: "voc",
    title: "Pascal VOC XML",
    desc: "One XML file per image with integer boxes (1-based).",
    files: "Annotations/*.xml · JPEGImages/",
  },
];

/** Export tab: choose format and options, see what will be exported, download a zip. */
export default function ExportPanel({ projectId }: { projectId: number }) {
  const [format, setFormat] = useState<Format>("coco");
  const [onlyDone, setOnlyDone] = useState(false);
  const [includeImages, setIncludeImages] = useState(true);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .get<Summary>(`/api/projects/${projectId}/export/summary?only_done=${onlyDone}`)
      .then((s) => !cancelled && setSummary(s))
      .catch((e) => !cancelled && setError((e as Error).message));
    return () => {
      cancelled = true;
    };
  }, [projectId, onlyDone]);

  const params = new URLSearchParams({
    format,
    only_done: String(onlyDone),
    include_images: String(includeImages),
  });
  const href = `/api/projects/${projectId}/export?${params}`;

  // Formats that can't store one of our annotation types convert it (never drop it).
  const note =
    summary && (format === "yolo_det" || format === "voc") && summary.polygons > 0
      ? `${summary.polygons} polygon(s) will be exported as their bounding boxes (this format stores boxes only).`
      : summary && format === "yolo_seg" && summary.boxes > 0
        ? `${summary.boxes} box(es) will be exported as 4-point polygons (YOLO segmentation needs polygons).`
        : null;
  const empty = summary !== null && summary.images === 0;

  return (
    <div className="max-w-3xl space-y-5">
      <fieldset className="grid gap-3 sm:grid-cols-2">
        <legend className="mb-2 text-sm font-medium">Format</legend>
        {FORMATS.map((f) => (
          <label
            key={f.id}
            className={`cursor-pointer rounded-lg border p-3 text-sm ${
              format === f.id ? "border-indigo-500 bg-indigo-50 ring-1 ring-indigo-500" : "border-slate-200 bg-white hover:border-slate-300"
            }`}
          >
            <input type="radio" name="format" value={f.id} checked={format === f.id} onChange={() => setFormat(f.id)} className="sr-only" />
            <span className="font-medium">{f.title}</span>
            <span className="mt-1 block text-slate-600">{f.desc}</span>
            <span className="mt-1 block font-mono text-xs text-slate-400">{f.files}</span>
          </label>
        ))}
      </fieldset>

      <div className="space-y-2 text-sm">
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} />
          Only images marked <b>done</b>
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={includeImages} onChange={(e) => setIncludeImages(e.target.checked)} />
          Include image files (uncheck for annotations only)
        </label>
      </div>

      {error && <Alert onClose={() => setError(null)}>{error}</Alert>}

      <div className="rounded-lg border border-slate-200 bg-white p-4 text-sm">
        {summary ? (
          <p>
            <b>{summary.images}</b> image(s) · <b>{summary.annotations}</b> annotation(s) ({summary.boxes} boxes,{" "}
            {summary.polygons} polygons) · <b>{summary.labels}</b> class(es)
          </p>
        ) : (
          <p className="text-slate-500">Counting…</p>
        )}
        {note && <p className="mt-2 text-amber-700">{note}</p>}
        <p className="mt-2 text-xs text-slate-500">
          Exported images are the ones you annotated on (camera rotation applied, 16-bit images converted to 8-bit), so
          coordinates match exactly. Class order = your label order.
        </p>
      </div>

      {empty ? (
        <p className="text-sm text-slate-500">Nothing to export{onlyDone ? " — no images are marked done yet." : "."}</p>
      ) : (
        <a
          href={href}
          download
          className="inline-block rounded bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700"
        >
          Download {FORMATS.find((f) => f.id === format)!.title} zip
        </a>
      )}
    </div>
  );
}
