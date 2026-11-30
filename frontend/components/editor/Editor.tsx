"use client";

/**
 * Annotation editor for one image: toolbar, canvas, sidebar.
 *
 * State lives here:
 *  - `history` (undo/redo) holds the image's full annotation list;
 *    every user action commits a new list.
 *  - `useAutosave` saves the current list to the server (debounced).
 *  - tool / selected annotation / active label / zoom view / polygon draft.
 */
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import Alert from "@/components/Alert";
import { frameCode } from "@/components/ImageGrid";
import StatusBadge from "@/components/StatusBadge";
import { api } from "@/lib/api";
import { imageUrl } from "@/lib/format";
import { makeAIBox, makeAIPolygon, makeBox, makePolygon, trackAIEdit, type Annotation, type AnnotationSet } from "@/lib/annotations";
import { dedupePolygon, fitView, polygonArea, zoomAt, type Point, type Polygon, type Rect, type View } from "@/lib/geometry";
import { canRedo, canUndo, commit, createHistory, redo, undo, type History } from "@/lib/history";
import type { AnnotationMode, ImageInfo, ImageNeighbors, ImageStatus, Issue, Label, NextImage, ProjectModelStatus } from "@/lib/types";
import { useAutosave } from "@/lib/useAutosave";
import { SLOW_AFTER_S, useElapsed } from "@/lib/useElapsed";
import ShortcutHelp from "./ShortcutHelp";
import { duplicateIds, toRect, visibleSuggestions, type Suggestion } from "@/lib/suggestions";
import { findDuplicates, outlineFromBox, sizeProblem, type DuplicatePair } from "@/lib/quality";
import type { SamPoint, Tool } from "./EditorCanvas";
import { IssuesPanel, LabelGuess } from "./SmartHints";
import SuggestionsPanel from "./SuggestionsPanel";
import { useAutoLabel, type AutoLabelMode } from "./useAutoLabel";
import { useInteractionLog } from "./useInteractionLog";
import { useSam, type SamResult } from "./useSam";

// Konva needs the browser's canvas, so the canvas is never rendered on the server.
const EditorCanvas = dynamic(() => import("./EditorCanvas"), {
  ssr: false,
  loading: () => <p className="p-4 text-sm text-slate-400">Loading editor…</p>,
});

type Action =
  | { type: "commit"; next: Annotation[] }
  | { type: "append"; items: Annotation[] } // add to whatever the list is NOW (safe after an await)
  | { type: "replace"; items: Annotation[] } // swap in new versions by id, if they still exist (safe after an await)
  | { type: "undo" }
  | { type: "redo" };

function reducer(h: History<Annotation[]>, a: Action): History<Annotation[]> {
  // (undo/redo are counted for the interaction log where they are dispatched)
  if (a.type === "commit") return commit(h, a.next);
  if (a.type === "append") return commit(h, [...h.present, ...a.items]);
  if (a.type === "replace") {
    const byId = new Map(a.items.map((x) => [x.id, x]));
    return commit(h, h.present.map((x) => byId.get(x.id) ?? x));
  }
  if (a.type === "undo") return undo(h);
  return redo(h);
}

const isTyping = (t: EventTarget | null) =>
  t instanceof HTMLElement && !!t.closest("input, textarea, select, [contenteditable]");

export default function Editor(props: {
  image: ImageInfo;
  labels: Label[];
  mode: AnnotationMode; // "manual": all AI tools hidden (baseline for the effort study)
  initial: AnnotationSet;
  nav: ImageNeighbors | null;
  backHref: string;
  onNavigate: (imageId: number) => void;
  checkOnOpen?: boolean; // opened from the project's mistake list: run the mistake finder
  onLabelAdded?: (label: Label) => void; // a label created from the editor's sidebar
  onModeChange?: (mode: AnnotationMode) => Promise<void>; // switch the project's AI on/off from here
}) {
  const { image, labels } = props;
  const assisted = props.mode === "assisted";
  const [history, dispatch] = useReducer(reducer, props.initial.annotations, createHistory);
  const annotations = history.present;
  const log = useInteractionLog(image.id, props.mode, annotations.length);
  const [imageStatus, setImageStatus] = useState<ImageStatus>(props.initial.image_status);
  const [tool, setTool] = useState<Tool>("bbox");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeLabelId, setActiveLabelId] = useState<number | null>(labels[0]?.id ?? null);
  const [draft, setDraft] = useState<Polygon | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [imgError, setImgError] = useState(false);
  const [panMode, setPanMode] = useState(false);
  const [help, setHelp] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  // New annotations that look like a second copy of an existing object ("same object?").
  const [dupes, setDupes] = useState<DuplicatePair[]>([]);
  // Bumped when an edit is refused, so the canvas redraws the shape where it was.
  const [resetNonce, setResetNonce] = useState(0);
  const container = useRef<HTMLDivElement>(null);

  const labelMap = useMemo(() => new Map(labels.map((l) => [l.id, l])), [labels]);
  const activeLabel = activeLabelId !== null ? labelMap.get(activeLabelId) : undefined;
  const selected = annotations.find((a) => a.id === selectedId) ?? null;

  const save = useAutosave(image.id, props.initial.revision, props.initial.annotations, annotations, (res) =>
    setImageStatus(res.image_status),
  );

  const apply = useCallback((next: Annotation[]) => dispatch({ type: "commit", next }), []);
  // Every edit goes through here; AI-created annotations get ai_status "modified" when changed.
  // Resizing / vertex edits that make a shape too small are refused (the shape snaps back).
  const update = useCallback(
    (a: Annotation) => {
      const before = annotations.find((x) => x.id === a.id);
      const reshaped = before && (before.w !== a.w || before.h !== a.h || before.points !== a.points);
      const problem = reshaped ? sizeProblem(a) : null;
      if (problem) {
        setMessage(`Edit undone: ${problem}`);
        setResetNonce((n) => n + 1);
        return;
      }
      log.count("edits");
      apply(annotations.map((x) => (x.id === a.id ? trackAIEdit(x, a) : x)));
    },
    [annotations, apply, log],
  );

  /** Run the duplicate check on freshly created annotations (shows the "same object?" bar). */
  const checkDuplicates = useCallback((created: Annotation[], all: Annotation[]) => {
    setDupes(findDuplicates(created, all));
  }, []);

  /** Add one new annotation if it is big enough; returns false (with a message) if not. */
  function addAnnotation(a: Annotation): boolean {
    const problem = sizeProblem(a);
    if (problem) {
      setMessage(`Not added: ${problem} Smaller shapes are usually accidental clicks.`);
      return false;
    }
    const next = [...annotations, a];
    apply(next);
    checkDuplicates([a], next);
    return true;
  }
  const undoRedo = useCallback(
    (type: "undo" | "redo") => {
      log.count("undos");
      dispatch({ type });
    },
    [log],
  );

  const sam = useSam(image.id, props.nav?.next_id ?? null, assisted);

  // ----- auto-label suggestions -----
  const auto = useAutoLabel(image.id, image.project_id);
  const duplicates = useMemo(() => duplicateIds(auto.suggestions, annotations), [auto.suggestions, annotations]);
  const visible = useMemo(
    () => visibleSuggestions(auto.suggestions, auto.threshold, duplicates, auto.perLabel),
    [auto.suggestions, auto.threshold, duplicates, auto.perLabel],
  );
  const autoWaited = useElapsed(auto.busy);
  const selectedSuggestion = visible.find((s) => s.id === auto.selectedId) ?? null;

  async function runAutoLabel(mode: AutoLabelMode = "text") {
    if (!assisted || auto.busy) return;
    const list = await auto.run(mode);
    if (!list) return;
    log.count("auto_runs");
    // "Suggested" = what the user actually got to see at the current threshold.
    log.count("auto_suggested", visibleSuggestions(list, auto.threshold, duplicateIds(list, annotations), auto.perLabel).length);
  }

  /**
   * Accept suggestions as annotations (source "auto"). As boxes by default;
   * `asMask` refines each box into a polygon with SAM (box prompt).
   */
  async function acceptSuggestions(list: Suggestion[], asMask = false) {
    if (list.length === 0) return;
    const created: Annotation[] = [];
    let kept = 0;
    for (const s of list) {
      if (!labelMap.has(s.label_id)) continue;
      const box = makeAIBox(s.label_id, toRect(s.bbox), "auto", s.score);
      let outlined: Annotation | null = null;
      if (asMask) {
        try {
          const polygon = await samOutline(box);
          outlined = polygon ? outlineFromBox(box, polygon) : null;
          if (!outlined) kept++;
        } catch (e) {
          setMessage(`Mask refinement failed, kept the box: ${(e as Error).message}`);
        }
      }
      created.push(outlined ?? box);
    }
    if (kept) setMessage(`${kept} suggestion(s) kept as boxes: SAM's outline did not match the box.`);
    dispatch({ type: "append", items: created });
    auto.remove(list.map((s) => s.id));
    log.count("auto_accepted", created.length);
    auto.sendFeedback(list.map((s) => ({ label_id: s.label_id, score: s.score, accepted: true })));
    checkDuplicates(created, [...annotations, ...created]);
  }

  /** SAM's outline for a box (box prompt), or null if SAM found nothing. */
  async function samOutline(a: Annotation): Promise<Polygon | null> {
    const r = await api.post<SamResult>(
      `/api/images/${image.id}/sam/predict`, { box: [a.x, a.y, a.x + a.w, a.y + a.h] }, { timeoutMs: 60_000 },
    );
    return r.found && r.polygon ? (r.polygon as Polygon) : null;
  }

  /**
   * Box → outline: replace boxes by SAM's outline of the same object (one undo step).
   * Boxes whose outline doesn't fill them (outlineFromBox) stay boxes.
   */
  const [outlining, setOutlining] = useState(false);
  async function outlineBoxes(list: Annotation[]) {
    const boxes = list.filter((a) => a.type === "bbox");
    if (!assisted || outlining || boxes.length === 0) return;
    setOutlining(true);
    setMessage(null);
    const done: Annotation[] = [];
    let kept = 0;
    try {
      for (const b of boxes) {
        const polygon = await samOutline(b);
        const o = polygon ? outlineFromBox(b, polygon) : null;
        if (o) done.push(o);
        else kept++;
      }
    } catch (e) {
      setMessage(`Outlining stopped: ${(e as Error).message}`);
    } finally {
      setOutlining(false);
    }
    if (done.length) {
      dispatch({ type: "replace", items: done });
      log.count("edits", done.length);
    }
    if (kept) {
      setMessage(
        `${done.length} box(es) outlined; ${kept} kept as box(es) because SAM's outline did not fill the box ` +
          "(try the Smart tool with a few clicks there).",
      );
    }
  }

  function rejectSuggestions(list: Suggestion[]) {
    auto.remove(list.map((s) => s.id));
    log.count("auto_rejected", list.length);
    auto.sendFeedback(list.map((s) => ({ label_id: s.label_id, score: s.score, accepted: false })));
  }

  // ----- image + canvas size -----
  useEffect(() => {
    const el = new window.Image();
    el.onload = () => {
      // Safety net for the coordinate convention: the pixels we draw on must be
      // exactly the working image the server measured, or every annotation
      // would be stored at the wrong position.
      if (el.naturalWidth !== image.width || el.naturalHeight !== image.height) {
        setImgError(true);
        setMessage(
          `Image size mismatch: the file is ${el.naturalWidth}×${el.naturalHeight} px but the server expects ` +
            `${image.width}×${image.height} px. Annotation is disabled for this image; please reload.`,
        );
        return;
      }
      setImg(el);
    };
    el.onerror = () => setImgError(true);
    el.src = imageUrl(image);
  }, [image]);

  useEffect(() => {
    const el = container.current;
    if (!el) return;
    const ro = new ResizeObserver(([entry]) =>
      setStage({ w: Math.floor(entry.contentRect.width), h: Math.floor(entry.contentRect.height) }),
    );
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fit = useCallback(() => {
    if (stage.w && stage.h) setView(fitView(image.width, image.height, stage.w, stage.h));
  }, [image.width, image.height, stage.w, stage.h]);

  // Fit once the canvas has a size.
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initial fit after the container is measured
    if (!view && stage.w && stage.h) fit();
  }, [view, stage, fit]);

  // ----- actions -----
  function requireLabel(): number | null {
    if (activeLabelId === null) {
      setMessage("Create a label first (project → Labels tab), then draw.");
      return null;
    }
    return activeLabelId;
  }

  function createBox(r: { x: number; y: number; w: number; h: number }) {
    const label = requireLabel();
    if (label === null) return;
    const a = makeBox(label, r);
    if (!addAnnotation(a)) return;
    log.count("manual_created");
    setSelectedId(a.id);
  }

  const finishPolygon = useCallback(() => {
    if (!draft) return;
    const pts = dedupePolygon(draft);
    if (pts.length < 3 || polygonArea(pts) < 1) {
      setMessage("A polygon needs at least 3 points that enclose an area.");
      return;
    }
    const label = requireLabel();
    if (label === null) return;
    const a = makePolygon(label, pts);
    if (!addAnnotation(a)) return; // draft kept, so the user can add more points
    log.count("manual_created");
    setDraft(null);
    setSelectedId(a.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- requireLabel reads current state
  }, [draft, annotations, apply, activeLabelId, log]);

  /**
   * Turn the current SAM preview into an annotation (polygon, or its box with Shift).
   * `labelId` comes from pressing 1–9 while the preview is shown ("click, then pick the label").
   */
  function acceptSam(asBox: boolean, labelId?: number) {
    const r = sam.result;
    if (!r?.polygon || !r.bbox) return;
    if (labelId !== undefined) setActiveLabelId(labelId);
    const label = labelId ?? requireLabel();
    if (label === null) return;
    const [x, y, w, h] = r.bbox;
    const a = asBox
      ? makeAIBox(label, { x, y, w, h }, "sam", r.score)
      : makeAIPolygon(label, r.polygon as Polygon, "sam", r.score);
    if (!addAnnotation(a)) return;
    log.count("sam_accepted");
    // Not left selected: in the smart tool the next 1–9 press is for the NEXT object.
    setSelectedId(null);
    sam.clear();
  }

  function deleteAnnotation(id: string) {
    log.count("deletions");
    apply(annotations.filter((a) => a.id !== id));
    if (selectedId === id) setSelectedId(null);
  }

  /** Answer to "same object?": yes = remove the new copies, no = keep both. */
  function resolveDuplicates(removeNew: boolean) {
    if (removeNew) {
      const gone = new Set(dupes.map((d) => d.newId));
      log.count("deletions", annotations.filter((a) => gone.has(a.id)).length);
      apply(annotations.filter((a) => !gone.has(a.id)));
      if (selectedId && gone.has(selectedId)) setSelectedId(null);
    }
    setDupes([]);
  }

  // Only pairs whose two annotations still exist (undo / delete makes a warning moot).
  const activeDupes = useMemo(() => {
    const ids = new Set(annotations.map((a) => a.id));
    return dupes.filter((d) => ids.has(d.newId) && ids.has(d.otherId));
  }, [dupes, annotations]);
  const [issueIds, setIssueIds] = useState<string[]>([]);
  const flaggedIds = useMemo(
    () => new Set([...activeDupes.flatMap((d) => [d.newId, d.otherId]), ...issueIds]),
    [activeDupes, issueIds],
  );

  function deleteSelected() {
    if (selectedId) deleteAnnotation(selectedId);
  }

  function chooseLabel(id: number) {
    setActiveLabelId(id);
    if (selected && selected.label_id !== id) update({ ...selected, label_id: id });
  }

  function changeTool(t: Tool) {
    setTool(t);
    setDraft(null);
    sam.clear();
    if (t !== "select") setSelectedId(null);
  }

  async function navigate(id: number | null | undefined) {
    if (!id) return;
    const ok = await save.flush();
    if (!ok && !window.confirm("Your latest changes could not be saved. Leave this image anyway?")) return;
    props.onNavigate(id);
  }

  /** "Label this one next": the unfinished image that should teach the project model most. */
  async function goSmartNext() {
    try {
      const r = await api.get<NextImage>(`/api/projects/${image.project_id}/next-image?current=${image.id}`);
      if (r.image_id === null) setMessage("Every image is done.");
      else void navigate(r.image_id);
    } catch (e) {
      setMessage((e as Error).message);
    }
  }

  function fixIssueBox(id: string, [x, y, w, h]: Issue["box"]) {
    const a = annotations.find((t) => t.id === id);
    if (!a) return;
    // A polygon whose box does not fit becomes the model's box (the outline can be redone with O).
    update(a.type === "bbox" ? { ...a, x, y, w, h } : { ...makeBox(a.label_id, { x, y, w, h }), id: a.id, source: a.source,
      ai_status: a.ai_status, confidence: a.confidence });
  }

  /** Tell the user when marking this image done just started automatic training. */
  async function announceAutoTraining() {
    try {
      const m = await api.get<ProjectModelStatus>(`/api/projects/${image.project_id}/model`);
      if (m.state === "training" && m.trigger === "auto" && m.started && Date.now() / 1000 - m.started < 30) {
        setMessage(
          `The project model is retraining on ${m.images} finished images in the background (a few minutes). ` +
            "Keep annotating; auto-label uses the new model when it is ready.",
        );
      }
    } catch {
      /* informational only */
    }
  }

  async function toggleDone() {
    if (!(await save.flush())) return;
    const next: ImageStatus = imageStatus === "done" ? (annotations.length ? "in_progress" : "unlabeled") : "done";
    try {
      const res = await api.patch<ImageInfo>(`/api/images/${image.id}`, { status: next });
      setImageStatus(res.status);
      if (res.status === "done" && assisted) void announceAutoTraining();
    } catch (e) {
      setMessage((e as Error).message);
    }
  }

  // Selection disappears if undo/redo removed the selected annotation.
  const visibleSelectedId = selected ? selectedId : null;

  // ----- keyboard shortcuts -----
  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => {});
  useEffect(() => {
    keyHandler.current = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key;

      if (mod && k.toLowerCase() === "z") {
        e.preventDefault();
        undoRedo(e.shiftKey ? "redo" : "undo");
        return;
      }
      if (mod && k.toLowerCase() === "y") {
        e.preventDefault();
        undoRedo("redo");
        return;
      }
      if (mod && k.toLowerCase() === "s") {
        e.preventDefault();
        void save.flush();
        return;
      }
      if (mod || e.altKey) return;

      if (k === " ") {
        e.preventDefault();
        setPanMode(true);
        return;
      }
      if (k === "Escape") {
        if (help) setHelp(false);
        else if (activeDupes.length) resolveDuplicates(false); // "keep both"
        else if (draft) setDraft(null);
        else if (sam.hasPrompts) sam.clear(); // reject the SAM suggestion
        else if (auto.selectedId) auto.setSelectedId(null);
        else setSelectedId(null);
        return;
      }
      if (k === "Enter" && tool === "smart" && sam.result?.polygon) {
        e.preventDefault();
        acceptSam(e.shiftKey);
        return;
      }
      if (k === "Backspace" && tool === "smart" && sam.hasPrompts) {
        e.preventDefault();
        sam.undoLastPrompt();
        return;
      }
      // Auto-label review: Enter accepts (selected, else best), Shift = as SAM mask,
      // Delete rejects the selected one, Tab cycles through them.
      if (k === "Enter" && visible.length > 0) {
        e.preventDefault();
        void acceptSuggestions([selectedSuggestion ?? visible[0]], e.shiftKey);
        return;
      }
      if ((k === "Delete" || k === "Backspace") && selectedSuggestion) {
        e.preventDefault();
        rejectSuggestions([selectedSuggestion]);
        return;
      }
      if (k === "Tab" && visible.length > 0) {
        e.preventDefault();
        const i = selectedSuggestion ? visible.indexOf(selectedSuggestion) : -1;
        const n = visible.length;
        // Tab = next, Shift+Tab = previous; from "nothing selected" start at the first / last.
        const next = i < 0 ? (e.shiftKey ? n - 1 : 0) : (i + (e.shiftKey ? n - 1 : 1)) % n;
        auto.setSelectedId(visible[next].id);
        return;
      }
      if (k === "Enter" && draft) {
        e.preventDefault();
        finishPolygon();
        return;
      }
      if (k === "Backspace" && draft) {
        e.preventDefault();
        setDraft(draft.length > 1 ? draft.slice(0, -1) : null);
        return;
      }
      if ((k === "Delete" || k === "Backspace") && visibleSelectedId) {
        e.preventDefault();
        deleteSelected();
        return;
      }
      if (k === "ArrowLeft") return void navigate(props.nav?.prev_id);
      if (k === "ArrowRight") return void navigate(props.nav?.next_id);
      if (/^[1-9]$/.test(k)) {
        const l = labels[Number(k) - 1];
        if (!l) return;
        if (tool === "smart" && sam.result?.polygon) acceptSam(e.shiftKey, l.id); // pick label = accept
        else chooseLabel(l.id);
        return;
      }
      const lower = k.toLowerCase();
      if (lower === "v") changeTool("select");
      else if (lower === "b") changeTool("bbox");
      else if (lower === "p") changeTool("polygon");
      else if (lower === "s" && assisted) changeTool("smart");
      else if (lower === "a" && assisted) void runAutoLabel("text");
      else if (lower === "e" && assisted) void runAutoLabel("examples");
      else if (lower === "o" && assisted) void outlineBoxes(e.shiftKey ? annotations : selected ? [selected] : []);
      else if (lower === "f") fit();
      else if (lower === "d") void toggleDone();
      else if (lower === "n" && assisted) void goSmartNext();
      else if (k === "?" || (k === "/" && e.shiftKey)) setHelp((h) => !h);
      else if ((k === "+" || k === "=") && view) setView(zoomAt(view, { x: stage.w / 2, y: stage.h / 2 }, 1.25));
      else if (k === "-" && view) setView(zoomAt(view, { x: stage.w / 2, y: stage.h / 2 }, 0.8));
    };
  });
  useEffect(() => {
    const down = (e: KeyboardEvent) => keyHandler.current(e);
    const up = (e: KeyboardEvent) => e.key === " " && setPanMode(false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const countByLabel = useMemo(() => {
    const m = new Map<number, number>();
    for (const a of annotations) m.set(a.label_id, (m.get(a.label_id) ?? 0) + 1);
    return m;
  }, [annotations]);
  const boxCount = annotations.filter((a) => a.type === "bbox").length;

  return (
    <div className="flex h-[calc(100vh-7.5rem)] min-h-[480px] flex-col gap-2">
      {/* ----- top bar ----- */}
      <div className="flex min-w-0 flex-wrap items-center gap-2.5 border-b border-rule pb-2.5 text-[14px]">
        <Link
          href={props.backHref}
          className="flex h-[34px] items-center gap-1.5 whitespace-nowrap rounded pl-1.5 pr-2.5 text-ink-2 hover:bg-sheet hover:text-ink"
          onClick={() => void save.flush()}
          title="Back to the project"
        >
          <Icon d="M15 6l-6 6 6 6" /> Images
        </Link>
        <span className="h-5 w-px bg-rule" />
        <span className="max-w-[32ch] truncate text-[15px] font-semibold" title={image.original_filename}>
          {image.original_filename}
        </span>
        <span className="whitespace-nowrap font-mono text-xs text-ink-3">
          {frameCode(image.id)}
          {props.nav ? ` · ${props.nav.index} / ${props.nav.total}` : ""}
        </span>
        <StatusBadge status={imageStatus} />
        <div className="flex gap-0.5">
          <IconButton disabled={!props.nav?.prev_id} onClick={() => void navigate(props.nav?.prev_id)} title="Previous image (←)">
            <Icon d="M15 6l-6 6 6 6" />
          </IconButton>
          <IconButton disabled={!props.nav?.next_id} onClick={() => void navigate(props.nav?.next_id)} title="Next image (→)">
            <Icon d="M9 6l6 6-6 6" />
          </IconButton>
        </div>
        <span className="flex-1" />
        {props.onModeChange && (
          <ModeSwitch
            mode={props.mode}
            onChange={async (m) => {
              if (m === props.mode || !(await save.flush())) return; // never lose unsaved work
              await props.onModeChange?.(m);
            }}
          />
        )}
        <div className="flex gap-0.5">
          <IconButton disabled={!canUndo(history)} onClick={() => undoRedo("undo")} title="Undo (Ctrl/⌘+Z)">
            <Icon d="M9 14L4 9l5-5M4 9h11a5 5 0 010 10h-3" />
          </IconButton>
          <IconButton disabled={!canRedo(history)} onClick={() => undoRedo("redo")} title="Redo (Ctrl/⌘+Shift+Z)">
            <Icon d="M15 14l5-5-5-5M20 9H9a5 5 0 000 10h3" />
          </IconButton>
        </div>
        <SaveIndicator state={save.state} onRetry={() => void save.flush()} />
        <span className="h-5 w-px bg-rule" />
        {assisted && (
          <button
            onClick={() => void goSmartNext()}
            className="flex h-8 items-center gap-2 whitespace-nowrap rounded border border-rule-2 pl-3 pr-2 hover:border-ink-3 hover:bg-sheet"
            title="Label this one next (N): the unfinished image the AI would learn most from"
          >
            Smart next ⇢ <span className="kbd text-ink-3">N</span>
          </button>
        )}
        <button
          onClick={() => void toggleDone()}
          className={`flex h-8 items-center gap-2 whitespace-nowrap rounded pl-3.5 pr-2 font-semibold transition-colors ${
            imageStatus === "done"
              ? "border border-ok text-ok hover:bg-sheet"
              : "bg-accent text-accent-ink hover:bg-accent-text"
          }`}
          title={imageStatus === "done" ? "Reopen this image (D)" : "Mark this image done (D)"}
        >
          {imageStatus === "done" ? "✓ Done · reopen" : "Mark done"} <span className="kbd">D</span>
        </button>
        <button
          onClick={() => setHelp(true)}
          title="Keyboard shortcuts (?)"
          className="grid h-8 w-8 place-items-center rounded border border-rule-2 font-mono text-ink-2 hover:bg-sheet hover:text-ink"
        >
          ?
        </button>
      </div>

      {message && <Alert onClose={() => setMessage(null)}>{message}</Alert>}
      {activeDupes.length > 0 && (
        <DuplicateBar
          pairs={activeDupes}
          annotations={annotations}
          labels={labelMap}
          onRemoveNew={() => resolveDuplicates(true)}
          onKeep={() => resolveDuplicates(false)}
        />
      )}
      {save.state.kind === "conflict" && (
        <Alert>
          {save.state.message}{" "}
          <button className="underline" onClick={() => window.location.reload()}>
            Reload
          </button>
        </Alert>
      )}

      <div className="flex min-h-0 flex-1 gap-3">
        {/* ----- tool rail ----- */}
        <nav aria-label="Tools" className="flex w-[56px] shrink-0 flex-col items-center gap-1 border-r border-rule pr-2">
          <RailButton active={tool === "select"} onClick={() => changeTool("select")} title="Select / edit (V)" k="V" d="M5 3l14 8-6.5 1.8L9.7 19z" />
          <RailButton active={tool === "bbox"} onClick={() => changeTool("bbox")} title="Bounding box (B)" k="B" d="M4 5h16v14H4z" />
          <RailButton active={tool === "polygon"} onClick={() => changeTool("polygon")} title="Polygon (P)" k="P" d="M12 3l8 6-3 11H7L4 9z" />
          {assisted && (
            <>
              <span className="mb-0.5 mt-2 w-7 border-t border-dashed border-rule-2" />
              <span className="font-mono text-[10px] tracking-[.08em] text-ink-3">AI</span>
              <RailButton
                active={tool === "smart"}
                onClick={() => changeTool("smart")}
                title="Smart tool: click an object and SAM outlines it (S)"
                k="S"
                d="M12 4c4.4 0 8 3.1 8 7.5S16.4 20 12 20s-8-3.6-8-8.5S7.6 4 12 4zM12 11v.01"
                ghost
              />
              <RailButton
                active={auto.busy}
                onClick={() => void runAutoLabel()}
                title={`Auto-label: detect objects using your label names (A)${auto.busy ? ` · detecting${autoWaited >= SLOW_AFTER_S ? ` ${autoWaited} s` : ""}` : ""}`}
                k="A"
                d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M9 9h6v6H9z"
                ghost
                working={auto.busy}
              />
            </>
          )}
          <span className="flex-1" />
          <RailButton onClick={() => view && setView(zoomAt(view, { x: stage.w / 2, y: stage.h / 2 }, 1.25))} title="Zoom in (+)" d="M11 5a6 6 0 110 12 6 6 0 010-12zM20 20l-4.5-4.5M11 8v6M8 11h6" />
          <span className="font-mono text-[10.5px] tabular-nums text-ink-3">{view ? Math.round(view.scale * 100) : 0}%</span>
          <RailButton onClick={() => view && setView(zoomAt(view, { x: stage.w / 2, y: stage.h / 2 }, 0.8))} title="Zoom out (−)" d="M11 5a6 6 0 110 12 6 6 0 010-12zM20 20l-4.5-4.5M8 11h6" />
          <RailButton onClick={fit} title="Fit to screen (F)" k="F" d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5" />
        </nav>

        {/* ----- canvas: the light table ----- */}
        <div
          ref={container}
          className={`relative min-w-0 flex-1 overflow-hidden border border-rule bg-lightbox [background-image:linear-gradient(var(--rule)_1px,transparent_1px),linear-gradient(90deg,var(--rule)_1px,transparent_1px)] [background-size:32px_32px] ${auto.busy ? "ai-sweep" : ""}`}
        >
          {imgError && <p className="p-4 text-sm text-err">The image file could not be loaded.</p>}
          {!img && !imgError && <p className="p-4 font-mono text-xs text-ink-3">DEVELOPING IMAGE…</p>}
          {img && view && stage.w > 0 && (
            <EditorCanvas
              image={img}
              imgW={image.width}
              imgH={image.height}
              width={stage.w}
              height={stage.h}
              view={view}
              onViewChange={setView}
              annotations={annotations}
              labels={labelMap}
              flaggedIds={flaggedIds}
              resetNonce={resetNonce}
              selectedId={visibleSelectedId}
              onSelect={setSelectedId}
              tool={tool}
              panMode={panMode}
              drawColor={activeLabel?.color ?? "#ffffff"}
              draftPolygon={draft}
              onDraftPolygonChange={setDraft}
              onFinishPolygon={finishPolygon}
              onCreateBox={createBox}
              onChange={update}
              samPoints={sam.points}
              samBox={sam.box}
              samPreview={(sam.result?.polygon as Polygon | undefined) ?? null}
              onSamPoint={(pt: Point, label: 0 | 1) => {
                log.count("sam_prompts");
                sam.addPoint({ ...pt, label } as SamPoint);
              }}
              onSamBox={(r: Rect) => {
                log.count("sam_prompts");
                sam.setBox(r);
              }}
              suggestions={visible}
              selectedSuggestionId={auto.selectedId}
              onSelectSuggestion={(id: string) => auto.setSelectedId(id)}
              onAcceptSuggestion={(s: Suggestion) => void acceptSuggestions([s])}
            />
          )}
          {tool === "smart" && (
            <p className="pointer-events-none absolute bottom-2 left-2 max-w-[90%] rounded bg-strip/80 px-2 py-1 font-mono text-[11px] text-strip-ink">
              {sam.statusText}
            </p>
          )}
          {tool === "polygon" && (
            <p className="pointer-events-none absolute bottom-2 left-2 rounded bg-strip/80 px-2 py-1 font-mono text-[11px] text-strip-ink">
              {draft?.length
                ? `${draft.length} point(s) · click the first point or press Enter to close · Backspace removes last · Esc cancels`
                : "Click to place polygon points"}
            </p>
          )}
        </div>

        {/* ----- sidebar ----- */}
        <aside className="flex w-80 shrink-0 flex-col gap-3 overflow-auto text-sm">
          {assisted ? (
            <>
              <div className="flex items-center gap-2 rounded border border-rule bg-sheet px-3 py-2 font-mono text-[11px] text-ink-2" title={sam.modelInfo}>
                <span className={`h-2 w-2 rounded-full ${sam.chip.color}`} />
                <span className="flex-1">{sam.chip.text}</span>
              </div>
              <SuggestionsPanel
                auto={auto}
                visible={visible}
                hiddenDuplicates={duplicates.size}
                labels={labelMap}
                onAccept={(list, asMask) => void acceptSuggestions(list, asMask)}
                onReject={rejectSuggestions}
                onRun={(mode) => void runAutoLabel(mode)}
              />
            </>
          ) : (
            <div
              className="flex items-center gap-2 rounded border border-rule bg-sheet px-3 py-2 font-mono text-[11px] text-ink-2"
              title="This project is in manual mode (project → Settings). AI tools are switched off."
            >
              <span className="h-2 w-2 rounded-full bg-slate-400" />
              <span className="flex-1">MANUAL MODE · AI TOOLS OFF</span>
            </div>
          )}

          <section className="rounded border border-rule bg-sheet p-3">
            <h3 className="mb-2 font-mono text-[11px] tracking-[.08em] text-ink-3">LABELS</h3>
            {labels.length === 0 ? (
              <p className="text-slate-500">No labels yet. Type the first one below, e.g. car.</p>
            ) : (
              <ul className="space-y-0.5">
                {labels.map((l, i) => (
                  <li key={l.id}>
                    <button
                      onClick={() => chooseLabel(l.id)}
                      className={`flex w-full items-center gap-2 rounded px-2 py-1 text-left ${
                        l.id === activeLabelId ? "bg-paper ring-1 ring-ink" : "hover:bg-paper"
                      }`}
                    >
                      <span className="w-4 font-mono text-xs text-slate-400">{i < 9 ? i + 1 : ""}</span>
                      <span className="h-3 w-3 rounded-sm" style={{ background: l.color }} />
                      <span className="flex-1 truncate">{l.name}</span>
                      <span className="text-xs text-slate-400">{countByLabel.get(l.id) ?? 0}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <NewLabel
              projectId={image.project_id}
              onAdded={(l) => {
                props.onLabelAdded?.(l);
                setActiveLabelId(l.id);
              }}
            />
          </section>

          <section className="rounded border border-rule bg-sheet p-3">
            <div className="mb-2 flex items-center gap-2">
              <h3 className="font-mono text-[11px] tracking-[.08em] text-ink-3">SHAPES · {annotations.length}</h3>
              {assisted && boxCount > 0 && (
                <button
                  onClick={() => void outlineBoxes(annotations)}
                  disabled={outlining}
                  className="ml-auto rounded border border-slate-300 px-2 py-0.5 text-xs hover:bg-slate-50 disabled:opacity-50"
                  title="Turn every box into an exact outline with SAM (Shift+O)"
                >
                  {outlining ? "Outlining…" : `Outline ${boxCount} box${boxCount > 1 ? "es" : ""}`}
                </button>
              )}
            </div>
            {annotations.length === 0 && (
              <p className="text-slate-500">
                Nothing marked yet. {assisted ? "Press A to let the AI suggest boxes, or pick" : "Pick"} a label above and
                draw with the Box (B) or Polygon (P) tool. Press D when the image is finished.
              </p>
            )}
            <ul className="space-y-0.5">
              {annotations.map((a, i) => {
                const l = labelMap.get(a.label_id);
                return (
                  <li
                    key={a.id}
                    className={`flex items-center gap-2 rounded px-2 py-1 ${
                      a.id === visibleSelectedId ? "bg-paper ring-1 ring-ink" : "hover:bg-paper"
                    }`}
                  >
                    <button
                      className="flex min-w-0 flex-1 items-center gap-2 text-left"
                      onClick={() => {
                        setTool("select");
                        setSelectedId(a.id);
                      }}
                    >
                      <span className="h-3 w-3 shrink-0 rounded-sm" style={{ background: l?.color }} />
                      <span className="truncate">
                        {i + 1}. {l?.name ?? "?"}
                      </span>
                      <span className="ml-auto font-mono text-[10.5px] uppercase text-ink-3">
                        {a.source && a.source !== "manual" ? "AI·" : ""}
                        {a.type === "bbox" ? "box" : `poly·${a.points?.length}`}
                      </span>
                    </button>
                    {assisted && a.type === "bbox" && (
                      <button
                        onClick={() => void outlineBoxes([a])}
                        disabled={outlining}
                        className="text-slate-400 hover:text-indigo-600 disabled:opacity-50"
                        title="Box → outline with SAM (O)"
                        aria-label="Turn box into outline"
                      >
                        ⬡
                      </button>
                    )}
                    <button
                      onClick={() => deleteAnnotation(a.id)}
                      className="text-slate-400 hover:text-red-600"
                      aria-label="Delete annotation"
                    >
                      ✕
                    </button>
                  </li>
                );
              })}
            </ul>
            {assisted && selected && (
              <LabelGuess
                imageId={image.id}
                annotation={selected}
                labels={labelMap}
                onChoose={(id) => update({ ...selected, label_id: id })}
              />
            )}
          </section>

          {assisted && (
            <IssuesPanel
              imageId={image.id}
              autoRun={!!props.checkOnOpen}
              annotations={annotations}
              labels={labelMap}
              saveFirst={save.flush}
              onAdd={(labelId, [x, y, w, h], score) => addAnnotation(makeAIBox(labelId, { x, y, w, h }, "auto", score))}
              onRelabel={(id, labelId) => {
                const a = annotations.find((t) => t.id === id);
                if (a) update({ ...a, label_id: labelId });
              }}
              onUseBox={fixIssueBox}
              onSelect={(id) => id && setSelectedId(id)}
              onFlag={setIssueIds}
            />
          )}

          <p className="px-1 font-mono text-[10.5px] tracking-[.04em] text-ink-3">
            {image.width} × {image.height} PX · COORDINATES ARE IMAGE PIXELS
          </p>
        </aside>
      </div>

      {help && <ShortcutHelp onClose={() => setHelp(false)} />}
    </div>
  );
}

/** "Same object?" prompt for new annotations that overlap an existing one of the same label. */
function DuplicateBar(p: {
  pairs: DuplicatePair[];
  annotations: Annotation[];
  labels: Map<number, Label>;
  onRemoveNew: () => void;
  onKeep: () => void;
}) {
  const index = (id: string) => p.annotations.findIndex((a) => a.id === id) + 1;
  const first = p.pairs[0];
  const label = p.labels.get(p.annotations.find((a) => a.id === first.newId)?.label_id ?? -1)?.name ?? "?";
  const text =
    p.pairs.length === 1
      ? `New "${label}" #${index(first.newId)} overlaps #${index(first.otherId)} (same label, IoU ${first.iou.toFixed(2)}).`
      : `${p.pairs.length} new annotations overlap existing ones of the same label (IoU > 0.5).`;
  return (
    <div role="alert" className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-sm text-amber-900">
      <span className="font-medium">Possible duplicate.</span>
      <span>{text} Same object?</span>
      <span className="ml-auto flex gap-2">
        <button onClick={p.onRemoveNew} className="rounded bg-amber-600 px-2.5 py-1 font-medium text-white hover:bg-amber-700">
          Yes, remove the new {p.pairs.length === 1 ? "one" : "ones"}
        </button>
        <button onClick={p.onKeep} className="rounded border border-amber-400 bg-white px-2.5 py-1 hover:bg-amber-100" title="Esc">
          No, keep both <kbd className="text-[10px] opacity-60">Esc</kbd>
        </button>
      </span>
    </div>
  );
}

function SaveIndicator({ state, onRetry }: { state: ReturnType<typeof useAutosave>["state"]; onRetry: () => void }) {
  const view = {
    saved: ["bg-ok", "SAVED", "text-ink-2"],
    dirty: ["bg-warn", "UNSAVED…", "text-ink-2"],
    saving: ["bg-warn animate-pulse", "SAVING…", "text-ink-2"],
    error: ["bg-err", "SAVE FAILED", "text-err"],
    conflict: ["bg-err", "CONFLICT", "text-err"],
  }[state.kind];
  return (
    <div
      className="flex min-w-[88px] items-center gap-[7px] font-mono text-xs"
      title={state.kind === "error" ? state.message : "Annotations are saved automatically"}
    >
      <span className={`h-2 w-2 rounded-full ${view[0]}`} />
      <span className={view[2]}>{view[1]}</span>
      {state.kind === "error" && (
        <button onClick={onRetry} className="text-accent-text underline">
          RETRY
        </button>
      )}
    </div>
  );
}

function Icon({ d, ghost }: { d: string; ghost?: boolean }) {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={d} strokeDasharray={ghost ? "3 2.4" : undefined} />
    </svg>
  );
}

/** Tool rail button: icon, shortcut in the corner; AI tools draw their icon dashed ("ghost"). */
function RailButton(p: {
  active?: boolean;
  onClick: () => void;
  title: string;
  d: string;
  k?: string;
  ghost?: boolean;
  working?: boolean;
}) {
  return (
    <button
      onClick={p.onClick}
      title={p.title}
      aria-label={p.title}
      aria-pressed={p.active}
      className={`relative grid h-11 w-11 place-items-center rounded transition-colors ${
        p.active ? "bg-ink text-paper" : "text-ink-2 hover:bg-sheet hover:text-ink"
      } ${p.ghost && !p.active ? "text-accent-text" : ""} ${p.working ? "ai-sweep" : ""}`}
    >
      <Icon d={p.d} ghost={p.ghost} />
      {p.k && <span className="absolute bottom-0.5 right-1 font-mono text-[10px] font-medium opacity-85">{p.k}</span>}
    </button>
  );
}

function IconButton(p: { onClick: () => void; title: string; disabled?: boolean; children: React.ReactNode }) {
  return (
    <button
      onClick={p.onClick}
      title={p.title}
      aria-label={p.title}
      disabled={p.disabled}
      className="grid h-8 w-8 place-items-center rounded text-ink-2 hover:bg-sheet hover:text-ink disabled:opacity-35"
    >
      {p.children}
    </button>
  );
}

/** Add a label without leaving the editor (more options: project → Labels tab). */
function NewLabel({ projectId, onAdded }: { projectId: number; onAdded: (l: Label) => void }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  async function add(e: React.FormEvent) {
    e.preventDefault();
    const n = name.trim();
    if (!n) return;
    setBusy(true);
    setError(null);
    try {
      onAdded(await api.post<Label>(`/api/projects/${projectId}/labels`, { name: n }));
      setName("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={add} className="mt-2 border-t border-rule pt-2">
      <div className="flex gap-1">
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Add a label, e.g. car"
          aria-label="New label name"
          maxLength={100}
          className="h-8 min-w-0 flex-1 rounded border border-rule-2 bg-paper px-2 text-[13px] outline-none placeholder:text-ink-3 focus:border-ink"
        />
        <button type="submit" disabled={busy || !name.trim()} className="h-8 rounded bg-ink px-3 text-[13px] font-medium text-paper disabled:opacity-40">
          {busy ? "…" : "Add"}
        </button>
      </div>
      {error && <p className="mt-1 text-xs text-red-700">{error}</p>}
    </form>
  );
}

/** "AI on / Manual" for the whole project (same as project → Settings → Annotation mode). */
function ModeSwitch({ mode, onChange }: { mode: AnnotationMode; onChange: (m: AnnotationMode) => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  const opts: [AnnotationMode, string, string][] = [
    ["assisted", "AI on", "Assisted: smart tool and auto-label available"],
    ["manual", "Manual", "Manual: all AI tools off (the baseline for measuring how much effort the AI saves)"],
  ];
  return (
    <div role="radiogroup" aria-label="Annotation mode" className="flex rounded border border-rule-2 p-0.5 font-mono text-[11px]">
      {opts.map(([m, text, title]) => (
        <button
          key={m}
          role="radio"
          aria-checked={mode === m}
          disabled={busy}
          title={`${title}. Applies to the whole project.`}
          onClick={async () => {
            setBusy(true);
            try {
              await onChange(m);
            } finally {
              setBusy(false);
            }
          }}
          className={`rounded-sm px-2 py-1 tracking-[.04em] ${mode === m ? (m === "assisted" ? "bg-accent text-accent-ink" : "bg-ink text-paper") : "text-ink-3 hover:text-ink"}`}
        >
          {text.toUpperCase()}
        </button>
      ))}
    </div>
  );
}
