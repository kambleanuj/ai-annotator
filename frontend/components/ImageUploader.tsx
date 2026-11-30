"use client";

import { useRef, useState } from "react";
import Alert from "@/components/Alert";
import { uploadWithProgress } from "@/lib/api";
import type { UploadFileResult, UploadResponse } from "@/lib/types";

const ACCEPT = ".jpg,.jpeg,.png,.webp,.tif,.tiff,.bmp,.zip";
const PARALLEL = 3; // files uploaded at the same time

/**
 * Drag-and-drop / file-picker upload. Each file is sent in its own request
 * (3 in parallel), so one failure doesn't affect the others and we can show
 * overall progress plus a per-file result list.
 */
export default function ImageUploader({ projectId, onUploaded }: { projectId: number; onUploaded: () => void }) {
  const [dragging, setDragging] = useState(false);
  const [progress, setProgress] = useState<{ sent: number; total: number; files: number; done: number } | null>(null);
  const [results, setResults] = useState<UploadFileResult[]>([]);
  const input = useRef<HTMLInputElement>(null);

  async function uploadAll(files: File[]) {
    if (files.length === 0 || progress) return;
    const total = files.reduce((s, f) => s + f.size, 0);
    const sentPerFile = new Array(files.length).fill(0);
    const collected: UploadFileResult[] = [];
    let done = 0;
    setResults([]);
    setProgress({ sent: 0, total, files: files.length, done: 0 });

    const update = () =>
      setProgress({ sent: sentPerFile.reduce((a, b) => a + b, 0), total, files: files.length, done });

    let next = 0;
    async function worker() {
      while (next < files.length) {
        const i = next++;
        const form = new FormData();
        form.append("files", files[i]);
        try {
          const res = await uploadWithProgress<UploadResponse>(`/api/projects/${projectId}/images`, form, (loaded) => {
            sentPerFile[i] = loaded;
            update();
          });
          collected.push(...res.results);
        } catch (e) {
          collected.push({ filename: files[i].name, status: "error", image_id: null, message: (e as Error).message });
        }
        sentPerFile[i] = files[i].size;
        done++;
        update();
      }
    }

    await Promise.all(Array.from({ length: Math.min(PARALLEL, files.length) }, worker));
    setProgress(null);
    setResults(collected);
    onUploaded();
  }

  const created = results.filter((r) => r.status === "created").length;
  const dupes = results.filter((r) => r.status === "duplicate").length;
  const errors = results.filter((r) => r.status === "error");

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          uploadAll(Array.from(e.dataTransfer.files));
        }}
        onClick={() => !progress && input.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        className={`crop-marks flex cursor-pointer flex-wrap items-center justify-center gap-x-4 gap-y-2 border border-dashed px-6 py-7 text-center transition-colors ${
          dragging ? "border-accent bg-accent-soft" : "border-rule-2 bg-lightbox hover:border-ink-3"
        }`}
      >
        <input
          ref={input}
          type="file"
          multiple
          accept={ACCEPT}
          className="hidden"
          onChange={(e) => {
            uploadAll(Array.from(e.target.files ?? []));
            e.target.value = "";
          }}
        />
        {progress ? (
          <div className="flex w-full max-w-xl items-center gap-4">
            <span className="whitespace-nowrap text-[15px]">
              Uploading{" "}
              <span className="font-mono">
                {progress.done} / {progress.files}
              </span>
            </span>
            <div className="flex flex-1 gap-0.5 bg-strip p-1">
              {Array.from({ length: 30 }, (_, i) => (
                <span
                  key={i}
                  className={`h-3 flex-1 transition-colors ${
                    progress.total && i < (progress.sent / progress.total) * 30 ? "bg-accent" : "bg-[#3a3630]"
                  }`}
                />
              ))}
            </div>
          </div>
        ) : (
          <>
            <span className="text-[15px]">Drop images or a zip on the light table</span>
            <span className="rounded border border-rule-2 bg-paper px-2.5 py-1 text-[13px]">Browse files</span>
            <span className="w-full font-mono text-[11px] tracking-[.04em] text-ink-3">
              JPG · PNG · WEBP · TIFF · BMP · ZIP — MAX 100 MB PER IMAGE
            </span>
          </>
        )}
      </div>

      {results.length > 0 && (
        <Alert kind={errors.length ? "error" : "success"} onClose={() => setResults([])}>
          <p>
            Added {created} image(s)
            {dupes > 0 && `, skipped ${dupes} already in this project`}
            {errors.length > 0 && `, ${errors.length} failed`}.
          </p>
          {errors.length > 0 && (
            <ul className="mt-1 max-h-40 list-disc overflow-auto pl-5 text-xs">
              {errors.map((r, i) => (
                <li key={i}>
                  <span className="font-medium">{r.filename}</span>: {r.message}
                </li>
              ))}
            </ul>
          )}
        </Alert>
      )}
    </div>
  );
}
