import type { ImageStatus } from "./types";

export const STATUS_LABEL: Record<ImageStatus, string> = {
  unlabeled: "Unlabeled",
  in_progress: "In progress",
  done: "Done",
};

export const STATUS_STYLE: Record<ImageStatus, string> = {
  unlabeled: "border border-rule-2 text-ink-2",
  in_progress: "border border-warn text-warn",
  done: "border border-ok text-ok",
};

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** URL of an image file. `version` (ImageInfo.file_version) lets the browser cache it safely. */
export const imageUrl = (img: { id: number; file_version: string }, variant: "working" | "original" | "thumb" = "working") =>
  `/api/images/${img.id}/file?variant=${variant}&v=${img.file_version}`;
