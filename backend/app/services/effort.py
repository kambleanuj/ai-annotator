"""Turns the interaction log (work_sessions) into tables for the effort evaluation.

Three views of the same data:
- session_rows: one row per editing session (raw log, sessions.csv)
- image_rows:   one row per image: all its sessions summed + its final annotations
                broken down by who made them (effort.csv)
- summarize:    per mode (assisted vs manual) totals and averages (shown in the UI)

An image counts for a mode only if ALL its sessions were in that mode; images
worked on in both modes are reported as "mixed" and left out of the averages,
so each average compares like with like.
"""

import csv
import io
from collections import defaultdict
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import COUNTER_FIELDS, Annotation, Image, Project, WorkSession
from app.schemas import EffortSummary, ModeSummary

SESSION_COLUMNS = (
    "session_id", "image_id", "filename", "mode", "started_at", "last_update",
    "active_s", "wall_s", *[f for f in COUNTER_FIELDS if f not in ("active_ms", "wall_ms")], "annotations_at_end",
)

IMAGE_COLUMNS = (
    "image_id", "filename", "width", "height", "status", "mode", "sessions",
    "active_s", "wall_s", *[f for f in COUNTER_FIELDS if f not in ("active_ms", "wall_ms")],
    "annotations", "ann_manual", "ann_sam", "ann_auto", "ai_accepted_unchanged", "ai_modified",
    "s_per_annotation",
)


def _seconds(ms: int) -> float:
    return round(ms / 1000, 1)


def session_rows(db: Session, project: Project) -> list[dict[str, Any]]:
    q = (
        select(WorkSession, Image.original_filename)
        .join(Image, Image.id == WorkSession.image_id)
        .where(Image.project_id == project.id)
        .order_by(WorkSession.created_at, WorkSession.id)
    )
    rows = []
    for s, filename in db.execute(q):
        row: dict[str, Any] = {
            "session_id": str(s.id),
            "image_id": s.image_id,
            "filename": filename,
            "mode": s.mode,
            "started_at": s.created_at.isoformat(),
            "last_update": s.updated_at.isoformat(),
            "active_s": _seconds(s.active_ms),
            "wall_s": _seconds(s.wall_ms),
        }
        for f in COUNTER_FIELDS:
            if f not in ("active_ms", "wall_ms"):
                row[f] = getattr(s, f)
        row["annotations_at_end"] = s.annotations_at_end
        rows.append(row)
    return rows


def image_rows(db: Session, project: Project) -> list[dict[str, Any]]:
    images = list(db.scalars(select(Image).where(Image.project_id == project.id).order_by(Image.id)))

    # Sum every counter per image, and collect the modes used (one GROUP BY query).
    sums = (
        select(
            WorkSession.image_id,
            func.count(),
            func.min(WorkSession.mode),
            func.max(WorkSession.mode),
            *[func.sum(getattr(WorkSession, f)) for f in COUNTER_FIELDS],
        )
        .join(Image, Image.id == WorkSession.image_id)
        .where(Image.project_id == project.id)
        .group_by(WorkSession.image_id)
    )
    per_image: dict[int, dict[str, Any]] = {}
    for image_id, n, mode_min, mode_max, *totals in db.execute(sums):
        per_image[image_id] = {
            "sessions": n,
            "mode": mode_min if mode_min == mode_max else "mixed",
            **{f: int(v or 0) for f, v in zip(COUNTER_FIELDS, totals, strict=True)},
        }

    # Final annotations per image, by source and AI outcome.
    ann: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    q = (
        select(Annotation.image_id, Annotation.source, Annotation.ai_status, func.count())
        .join(Image, Image.id == Annotation.image_id)
        .where(Image.project_id == project.id)
        .group_by(Annotation.image_id, Annotation.source, Annotation.ai_status)
    )
    for image_id, source, ai_status, n in db.execute(q):
        a = ann[image_id]
        a["annotations"] += n
        a[f"ann_{source}"] += n
        if ai_status in ("accepted_unchanged", "modified"):
            a[f"ai_{ai_status}"] += n

    rows = []
    for img in images:
        s = per_image.get(img.id, {"sessions": 0, "mode": ""})
        a = ann.get(img.id, {})
        n_ann = a.get("annotations", 0)
        active_ms = s.get("active_ms", 0)
        row: dict[str, Any] = {
            "image_id": img.id,
            "filename": img.original_filename,
            "width": img.width,
            "height": img.height,
            "status": img.status,
            "mode": s["mode"],
            "sessions": s["sessions"],
            "active_s": _seconds(active_ms),
            "wall_s": _seconds(s.get("wall_ms", 0)),
        }
        for f in COUNTER_FIELDS:
            if f not in ("active_ms", "wall_ms"):
                row[f] = s.get(f, 0)
        row.update(
            annotations=n_ann,
            ann_manual=a.get("ann_manual", 0),
            ann_sam=a.get("ann_sam", 0),
            ann_auto=a.get("ann_auto", 0),
            ai_accepted_unchanged=a.get("ai_accepted_unchanged", 0),
            ai_modified=a.get("ai_modified", 0),
            s_per_annotation=round(active_ms / 1000 / n_ann, 2) if n_ann and active_ms else None,
        )
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> EffortSummary:
    """Per-mode totals from image_rows()."""
    modes = []
    for mode in ("assisted", "manual"):
        mine = [r for r in rows if r["mode"] == mode]
        active_s = sum(r["active_s"] for r in mine)
        n_ann = sum(r["annotations"] for r in mine)
        clicks = sum(r["clicks"] for r in mine)
        keys = sum(r["key_presses"] for r in mine)
        modes.append(
            ModeSummary(
                mode=mode,
                sessions=sum(r["sessions"] for r in mine),
                images=len(mine),
                active_s=round(active_s, 1),
                annotations=n_ann,
                clicks=clicks,
                key_presses=keys,
                s_per_image=round(active_s / len(mine), 1) if mine else None,
                s_per_annotation=round(active_s / n_ann, 2) if n_ann else None,
                actions_per_annotation=round((clicks + keys) / n_ann, 2) if n_ann else None,
            )
        )
    return EffortSummary(modes=modes, mixed_images=sum(1 for r in rows if r["mode"] == "mixed"))


def to_csv(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    return buf.getvalue()
