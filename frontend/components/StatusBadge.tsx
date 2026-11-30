import { STATUS_LABEL, STATUS_STYLE } from "@/lib/format";
import type { ImageStatus } from "@/lib/types";

export default function StatusBadge({ status }: { status: ImageStatus }) {
  return (
    <span className={`rounded-sm px-1.5 py-0.5 font-mono text-[10.5px] uppercase tracking-[.06em] ${STATUS_STYLE[status]}`}>
      {STATUS_LABEL[status]}
    </span>
  );
}
