"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Health } from "@/lib/types";

/** Small header indicator: polls /api/health every 10 s. */
export default function HealthDot() {
  const [state, setState] = useState<"checking" | "ok" | "db" | "down">("checking");

  useEffect(() => {
    let cancelled = false;
    async function check() {
      try {
        const h = await api.get<Health>("/api/health");
        if (!cancelled) setState(h.database === "ok" ? "ok" : "db");
      } catch (err) {
        const body = (err as { body?: Health }).body;
        if (!cancelled) setState(body ? "db" : "down");
      }
    }
    check();
    const id = setInterval(check, 10_000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  const view = {
    checking: ["bg-slate-300", "Checking server…"],
    ok: ["bg-emerald-500", "Server OK"],
    db: ["bg-amber-500", "Database unreachable"],
    down: ["bg-red-500", "Server unreachable"],
  }[state];

  return (
    <span className="flex items-center gap-2 text-xs text-slate-500" title={view[1]}>
      <span className={`inline-block h-2.5 w-2.5 rounded-full ${view[0]}`} />
      <span className={state === "ok" ? "sr-only" : ""}>{view[1]}</span>
    </span>
  );
}
