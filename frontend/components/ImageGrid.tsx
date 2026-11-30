"use client";

import Link from "next/link";
import { imageUrl } from "@/lib/format";
import type { ImageInfo, ImageStatus } from "@/lib/types";

const MARK: Record<ImageStatus, string> = { unlabeled: "TO DO", in_progress: "IN PROGRESS", done: "DONE" };

/** Unfinished frames are shown as film negatives (to do) or sepia (in progress); finished ones are "developed". */
const FILM: Record<ImageStatus, string> = {
  unlabeled: "[filter:invert(1)_sepia(.55)_saturate(1.2)_hue-rotate(-15deg)_brightness(.7)_contrast(.9)]",
  in_progress: "[filter:sepia(.85)_brightness(.85)]",
  done: "animate-develop",
};

export const frameCode = (id: number) => `IMG ${String(id).padStart(3, "0")}`;

/**
 * Contact sheet: the images as frames on a dark film strip, each with a film-edge
 * caption ("IMG 014 ▸ DONE"). Clicking opens the image (keeping the status filter).
 * Hovering a negative shows it developed.
 */
export default function ImageGrid({
  images,
  filter,
  onDelete,
}: {
  images: ImageInfo[];
  filter: ImageStatus | null;
  onDelete: (img: ImageInfo) => void;
}) {
  const query = filter ? `?status=${filter}` : "";
  return (
    <ul className="sprockets grid grid-cols-2 gap-x-4 gap-y-5 px-4 pb-6 pt-6 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
      {images.map((img) => (
        <li key={img.id} className="group relative flex min-w-0 flex-col gap-1.5">
          <div className="flex justify-between gap-2 font-mono text-[10.5px] tracking-[.06em] text-strip-ink-2">
            <span className={img.status === "done" ? "text-strip-ink" : ""}>
              {frameCode(img.id)} ▸ {MARK[img.status]}
            </span>
          </div>
          <Link
            href={`/projects/${img.project_id}/images/${img.id}${query}`}
            className="relative block aspect-[3/2] overflow-hidden bg-black/40 outline-offset-2 hover:outline hover:outline-2 hover:outline-accent"
            title={img.original_filename}
          >
            {/* eslint-disable-next-line @next/next/no-img-element -- thumbnails come from our API, not static assets */}
            <img
              src={imageUrl(img, "thumb")}
              alt={img.original_filename}
              loading="lazy"
              className={`h-full w-full object-contain transition-[filter] duration-300 group-hover:filter-none ${FILM[img.status]}`}
            />
          </Link>
          <div className="flex items-center justify-between gap-2 font-mono text-[10.5px] tracking-[.04em] text-strip-ink-2">
            <span className="truncate" title={img.original_filename}>
              {img.original_filename}
            </span>
            <button
              onClick={() => onDelete(img)}
              className="hidden shrink-0 rounded px-1 text-[#ff8a7a] hover:bg-white/10 group-hover:block"
              aria-label={`Delete ${img.original_filename}`}
            >
              DELETE
            </button>
          </div>
        </li>
      ))}
    </ul>
  );
}
