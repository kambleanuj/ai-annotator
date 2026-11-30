"use client";

/**
 * The drawing surface of the annotation editor (Konva canvas).
 *
 * Coordinates: every shape lives inside ONE Konva Group whose transform is the
 * current View (zoom + pan). So shapes are always positioned in IMAGE pixels,
 * and the only conversions are the screenToImage / imageToScreen calls from
 * lib/geometry.ts (for the mouse position and for drag limits).
 *
 * This component is "controlled": it owns only short-lived interaction state
 * (a box being dragged out, a vertex being moved, panning). All real changes
 * are reported to the parent via callbacks, which records them in undo history.
 */
import type Konva from "konva";
import { useEffect, useRef, useState } from "react";
import { Circle, Group, Image as KonvaImage, Label as KLabel, Layer, Line, Rect, Stage, Tag, Text, Transformer } from "react-konva";
import { withPoints, withRect, type Annotation } from "@/lib/annotations";
import {
  clamp,
  clampPoint,
  clampRect,
  clampTranslation,
  distance,
  imageToScreen,
  panBy,
  rectFromCorners,
  screenToImage,
  translatePolygon,
  zoomAt,
  type Point,
  type Polygon,
  type Rect as R,
  type View,
} from "@/lib/geometry";
import { MIN_SIZE_PX } from "@/lib/quality";
import type { Suggestion } from "@/lib/suggestions";
import type { Label } from "@/lib/types";

export type Tool = "select" | "bbox" | "polygon" | "smart";
export type SamPoint = { x: number; y: number; label: 0 | 1 };

/** Boxes smaller than this on screen are treated as accidental clicks. */
const MIN_DRAG_SCREEN_PX = 3;
/** Clicking within this many screen px of the first vertex closes a polygon. */
const CLOSE_RADIUS_SCREEN_PX = 8;

type Props = {
  image: HTMLImageElement;
  imgW: number;
  imgH: number;
  width: number;
  height: number;
  view: View;
  onViewChange: (v: View) => void;
  annotations: Annotation[];
  labels: Map<number, Label>;
  selectedId: string | null;
  flaggedIds: Set<string>; // possible duplicates: drawn with an amber dashed outline
  resetNonce: number; // changes when an edit was refused: remount shapes to snap them back
  onSelect: (id: string | null) => void;
  tool: Tool;
  panMode: boolean; // space held
  drawColor: string;
  draftPolygon: Polygon | null;
  onDraftPolygonChange: (p: Polygon | null) => void;
  onFinishPolygon: () => void;
  onCreateBox: (r: R) => void;
  onChange: (a: Annotation) => void;
  // Smart tool (SAM): prompts and the current prediction preview, all in image px.
  samPoints: SamPoint[];
  samBox: R | null;
  samPreview: Polygon | null;
  onSamPoint: (p: Point, label: 0 | 1) => void;
  onSamBox: (r: R) => void;
  // Auto-label suggestions (not saved yet): dashed, translucent.
  suggestions: Suggestion[];
  selectedSuggestionId: string | null;
  onSelectSuggestion: (id: string) => void;
  onAcceptSuggestion: (s: Suggestion) => void;
};

/**
 * "Marching ants" offset for AI suggestions (ghost outlines), ~12 fps while any
 * are shown. Stops when animations are paused (header switch) or the user
 * prefers reduced motion.
 */
function useMarch(active: boolean): number {
  const [offset, setOffset] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => {
      if (document.documentElement.dataset.motion === "paused") return;
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      setOffset((o) => (o + 1) % 20);
    }, 80);
    return () => window.clearInterval(id);
  }, [active]);
  return offset;
}

export default function EditorCanvas(p: Props) {
  const march = useMarch(p.suggestions.length > 0);
  const stageRef = useRef<Konva.Stage>(null);
  const trRef = useRef<Konva.Transformer>(null);
  const selectedRectRef = useRef<Konva.Rect>(null);

  // A rectangle being dragged out: a new box (box tool) or a SAM box prompt (smart tool).
  const [boxDraft, setBoxDraft] = useState<{ start: Point; end: Point; startScreen: Point; forSam: boolean } | null>(null);
  const [pan, setPan] = useState<{ start: Point; view: View } | null>(null);
  const [cursor, setCursor] = useState<Point | null>(null); // image coords, for the polygon rubber band
  const [live, setLive] = useState<{ id: string; points: Polygon } | null>(null); // vertex being dragged

  const { view, imgW, imgH } = p;
  const s = view.scale;
  const editable = p.tool === "select" && !p.panMode;

  // Attach the resize handles to the selected box.
  const selected = p.annotations.find((a) => a.id === p.selectedId) ?? null;
  useEffect(() => {
    const tr = trRef.current;
    if (!tr) return;
    tr.nodes(selected?.type === "bbox" && editable && selectedRectRef.current ? [selectedRectRef.current] : []);
    tr.getLayer()?.batchDraw();
  }, [selected, editable, p.resetNonce]);

  /** Mouse position in SCREEN (canvas) pixels, from any mouse event. */
  function screenPos(evt: MouseEvent): Point {
    const box = stageRef.current!.container().getBoundingClientRect();
    return { x: evt.clientX - box.left, y: evt.clientY - box.top };
  }
  const imagePos = (evt: MouseEvent) => screenToImage(screenPos(evt), view);

  // While panning or dragging out a box, follow the mouse even outside the canvas.
  useEffect(() => {
    if (!pan && !boxDraft) return;
    function move(e: MouseEvent) {
      if (pan) {
        const sp = screenPos(e);
        p.onViewChange(panBy(pan.view, sp.x - pan.start.x, sp.y - pan.start.y));
      } else if (boxDraft) {
        setBoxDraft({ ...boxDraft, end: clampPoint(imagePos(e), imgW, imgH) });
      }
    }
    function up(e: MouseEvent) {
      if (boxDraft) {
        const end = clampPoint(imagePos(e), imgW, imgH);
        const r = clampRect(rectFromCorners(boxDraft.start, end), imgW, imgH);
        const dragged = r.w * s >= MIN_DRAG_SCREEN_PX && r.h * s >= MIN_DRAG_SCREEN_PX && r.w >= 1 && r.h >= 1;
        if (boxDraft.forSam) {
          // Smart tool: a click is a positive point, a drag is a box prompt.
          if (distance(boxDraft.startScreen, screenPos(e)) < MIN_DRAG_SCREEN_PX || !dragged) p.onSamPoint(boxDraft.start, 1);
          else p.onSamBox(r);
        } else if (dragged) {
          p.onCreateBox(r);
        }
        setBoxDraft(null);
      }
      setPan(null);
    }
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
    return () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- handlers read the latest props each render
  }, [pan, boxDraft, view, imgW, imgH]);

  function onMouseDown(e: Konva.KonvaEventObject<MouseEvent>) {
    const evt = e.evt;
    const onBackground = e.target === e.target.getStage() || e.target.name() === "background";

    // Pan: middle button, space+drag, or dragging empty space with the select tool.
    if (evt.button === 1 || p.panMode || (p.tool === "select" && evt.button === 0 && onBackground)) {
      evt.preventDefault();
      if (p.tool === "select" && onBackground && evt.button === 0 && !p.panMode) p.onSelect(null);
      setPan({ start: screenPos(evt), view });
      return;
    }
    if (p.tool === "smart" && (evt.button === 2 || evt.altKey)) {
      p.onSamPoint(clampPoint(imagePos(evt), imgW, imgH), 0); // negative click: "not this"
      return;
    }
    if (evt.button !== 0) return;

    if (p.tool === "bbox" || p.tool === "smart") {
      const start = clampPoint(imagePos(evt), imgW, imgH);
      setBoxDraft({ start, end: start, startScreen: screenPos(evt), forSam: p.tool === "smart" });
    } else if (p.tool === "polygon") {
      const pt = clampPoint(imagePos(evt), imgW, imgH);
      const draft = p.draftPolygon ?? [];
      // Click on the first vertex closes the polygon.
      if (draft.length >= 3) {
        const first = imageToScreen({ x: draft[0][0], y: draft[0][1] }, view);
        if (distance(first, screenPos(evt)) <= CLOSE_RADIUS_SCREEN_PX) {
          p.onFinishPolygon();
          return;
        }
      }
      p.onDraftPolygonChange([...draft, [pt.x, pt.y]]);
    }
  }

  function onWheel(e: Konva.KonvaEventObject<WheelEvent>) {
    e.evt.preventDefault();
    const factor = Math.exp(-e.evt.deltaY * 0.0015);
    p.onViewChange(zoomAt(view, screenPos(e.evt), factor));
  }

  function onMouseMove(e: Konva.KonvaEventObject<MouseEvent>) {
    if (p.tool === "polygon" && p.draftPolygon) setCursor(clampPoint(imagePos(e.evt), imgW, imgH));
  }

  // ----- drag limits (Konva gives/expects ABSOLUTE = screen positions) -----

  /** Keep a dragged box fully inside the image. `pos` is its top-left on screen. */
  const boxDragBound = (a: Annotation) => (pos: Konva.Vector2d) => {
    const ip = screenToImage(pos, view);
    return imageToScreen({ x: clamp(ip.x, 0, imgW - a.w), y: clamp(ip.y, 0, imgH - a.h) }, view);
  };

  /** Keep a dragged polygon inside the image. `pos` is its group's offset on screen. */
  const polyDragBound = (a: Annotation) => (pos: Konva.Vector2d) => {
    const t = screenToImage(pos, view); // translation in image px (group origin = image origin)
    const c = clampTranslation({ x: a.x, y: a.y, w: a.w, h: a.h }, t.x, t.y, imgW, imgH);
    return imageToScreen(c, view);
  };

  const vertexDragBound = (pos: Konva.Vector2d) => imageToScreen(clampPoint(screenToImage(pos, view), imgW, imgH), view);

  const cursorStyle = pan ? "grabbing" : p.panMode ? "grab" : p.tool === "select" ? "default" : "crosshair";
  const sw = 2 / s; // 2 screen px stroke at any zoom

  return (
    <Stage
      ref={stageRef}
      width={p.width}
      height={p.height}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onWheel={onWheel}
      onDblClick={() => {
        // The two clicks of a double-click already added (duplicate) points; closing dedupes them.
        if (p.tool === "polygon" && p.draftPolygon && p.draftPolygon.length >= 3) p.onFinishPolygon();
      }}
      onContextMenu={(e) => e.evt.preventDefault()}
      style={{ cursor: cursorStyle }}
    >
      <Layer>
        <Group x={view.x} y={view.y} scaleX={s} scaleY={s}>
          <KonvaImage image={p.image} width={imgW} height={imgH} name="background" />

          {p.annotations.map((a) => {
            const color = p.labels.get(a.label_id)?.color ?? "#888888";
            const isSel = a.id === p.selectedId;
            const listening = editable; // drawing tools draw over shapes instead of selecting them
            // No cancelBubble here: the event must still reach the polygon's draggable
            // Group (Konva starts dragging from its own mousedown listener). The stage
            // handler ignores it because the target is a shape, not the background.
            const select = (e: Konva.KonvaEventObject<MouseEvent>) => {
              if (e.evt.button !== 0 || !editable) return;
              p.onSelect(a.id);
            };

            if (a.type === "bbox") {
              return (
                <Rect
                  key={`${a.id}:${p.resetNonce}`}
                  ref={isSel ? selectedRectRef : undefined}
                  x={a.x}
                  y={a.y}
                  width={a.w}
                  height={a.h}
                  stroke={color}
                  strokeWidth={isSel ? sw * 1.5 : sw}
                  fill={color + (isSel ? "40" : "1f")}
                  listening={listening}
                  draggable={isSel && editable}
                  dragBoundFunc={boxDragBound(a)}
                  onMouseDown={select}
                  onDragEnd={(e) => p.onChange(withRect(a, { x: e.target.x(), y: e.target.y(), w: a.w, h: a.h }))}
                  onTransformEnd={(e) => {
                    const n = e.target as Konva.Rect;
                    const r = clampRect(
                      { x: n.x(), y: n.y(), w: n.width() * n.scaleX(), h: n.height() * n.scaleY() }, imgW, imgH,
                    );
                    n.scaleX(1);
                    n.scaleY(1);
                    if (r.w >= MIN_SIZE_PX && r.h >= MIN_SIZE_PX) p.onChange(withRect(a, r));
                    else n.getLayer()?.batchDraw(); // too small: snap back
                  }}
                />
              );
            }

            const pts = live?.id === a.id ? live.points : a.points!;
            return (
              <Group
                key={`${a.id}:${p.resetNonce}`}
                draggable={isSel && editable}
                dragBoundFunc={polyDragBound(a)}
                onDragEnd={(e) => {
                  if (e.target !== e.currentTarget) return; // a vertex handle, not the polygon
                  const dx = e.target.x();
                  const dy = e.target.y();
                  e.target.position({ x: 0, y: 0 });
                  p.onChange(withPoints(a, translatePolygon(a.points!, dx, dy)));
                }}
              >
                <Line
                  points={pts.flat()}
                  closed
                  stroke={color}
                  strokeWidth={isSel ? sw * 1.5 : sw}
                  fill={color + (isSel ? "40" : "1f")}
                  listening={listening}
                  onMouseDown={select}
                />
                {isSel && editable && (
                  <PolygonHandles
                    points={pts}
                    scale={s}
                    color={color}
                    dragBound={vertexDragBound}
                    onMove={(np) => setLive({ id: a.id, points: np })}
                    onCommit={(np) => {
                      setLive(null);
                      p.onChange(withPoints(a, np));
                    }}
                  />
                )}
              </Group>
            );
          })}

          {/* Possible duplicates ("same object?"): amber dashed outline on both shapes */}
          {p.annotations
            .filter((a) => p.flaggedIds.has(a.id))
            .map((a) =>
              a.type === "bbox" ? (
                <Rect key={`dup-${a.id}`} x={a.x} y={a.y} width={a.w} height={a.h} stroke="#e0a33a"
                  strokeWidth={sw * 2} dash={[6 / s, 4 / s]} listening={false} />
              ) : (
                <Line key={`dup-${a.id}`} points={a.points!.flat()} closed stroke="#e0a33a"
                  strokeWidth={sw * 2} dash={[6 / s, 4 / s]} listening={false} />
              ),
            )}

          {/* Auto-label suggestions (click = select in the Select tool, double-click = accept) */}
          {p.suggestions.map((sg) => {
            const label = p.labels.get(sg.label_id);
            const color = label?.color ?? "#888888";
            const sel = sg.id === p.selectedSuggestionId;
            const [x, y, w, h] = sg.bbox;
            const tagH = 15 / s;
            return (
              <Group key={`sg-${sg.id}`}>
                <Rect
                  x={x}
                  y={y}
                  width={w}
                  height={h}
                  stroke={color}
                  strokeWidth={sel ? sw * 2 : sw}
                  dash={[6 / s, 4 / s]}
                  dashOffset={-march / s}
                  fill={color + (sel ? "33" : "14")}
                  listening={editable}
                  onMouseDown={(e) => {
                    if (e.evt.button !== 0) return;
                    e.cancelBubble = true; // not draggable, so stopping here is fine (no pan)
                    p.onSelectSuggestion(sg.id);
                  }}
                  onDblClick={() => p.onAcceptSuggestion(sg)}
                />
                <KLabel x={x} y={y >= tagH ? y - tagH : y} listening={false} opacity={sel ? 1 : 0.75}>
                  <Tag fill="#faf7f1" stroke={color} strokeWidth={1 / s} dash={[3 / s, 2 / s]} />
                  <Text text={`${label?.name ?? "?"} ${sg.score.toFixed(2)}`} fontSize={11 / s} padding={2 / s} fill="#1c1a16" fontFamily="IBM Plex Mono, monospace" />
                </KLabel>
              </Group>
            );
          })}

          {/* Label names, drawn above every shape */}
          {p.annotations.map((a) => {
            const label = p.labels.get(a.label_id);
            if (!label) return null;
            const tagH = 15 / s; // 11 px text + padding, in image px
            return (
              // Above the shape's top-left corner, or just inside it at the top edge of the image.
              <KLabel key={`t-${a.id}`} x={a.x} y={a.y >= tagH ? a.y - tagH : a.y} listening={false} opacity={0.9}>
                <Tag fill={label.color} />
                <Text text={label.name} fontSize={11 / s} padding={2 / s} fill={textColorOn(label.color)} />
              </KLabel>
            );
          })}

          {/* Box being dragged out */}
          {boxDraft && (
            <Rect
              {...(({ x, y, w, h }) => ({ x, y, width: w, height: h }))(rectFromCorners(boxDraft.start, boxDraft.end))}
              stroke={p.drawColor}
              strokeWidth={sw}
              dash={[6 / s, 4 / s]}
              listening={false}
            />
          )}

          {/* Polygon being drawn */}
          {p.draftPolygon && p.draftPolygon.length > 0 && (
            <>
              <Line
                points={[...p.draftPolygon.flat(), ...(cursor ? [cursor.x, cursor.y] : [])]}
                stroke={p.drawColor}
                strokeWidth={sw}
                dash={[6 / s, 4 / s]}
                listening={false}
              />
              {p.draftPolygon.map(([x, y], i) => (
                <Circle
                  key={i}
                  x={x}
                  y={y}
                  radius={(i === 0 && p.draftPolygon!.length >= 3 ? 6 : 3.5) / s}
                  fill={i === 0 ? "#ffffff" : p.drawColor}
                  stroke={p.drawColor}
                  strokeWidth={1.5 / s}
                  listening={false}
                />
              ))}
            </>
          )}

          {/* Smart tool (SAM): prediction preview, box prompt, clicks */}
          {p.tool === "smart" && p.samPreview && (
            <Line
              points={p.samPreview.flat()}
              closed
              stroke={p.drawColor}
              strokeWidth={sw * 1.5}
              dash={[8 / s, 5 / s]}
              fill={p.drawColor + "55"}
              listening={false}
            />
          )}
          {p.tool === "smart" && p.samBox && (
            <Rect
              x={p.samBox.x}
              y={p.samBox.y}
              width={p.samBox.w}
              height={p.samBox.h}
              stroke="#ffffff"
              strokeWidth={sw}
              dash={[4 / s, 4 / s]}
              listening={false}
            />
          )}
          {p.tool === "smart" &&
            p.samPoints.map((pt, i) => (
              <Group key={`sp${i}`} x={pt.x} y={pt.y} listening={false}>
                <Circle radius={7 / s} fill={pt.label ? "#2f6b45" : "#d23f0a"} stroke="#ffffff" strokeWidth={2 / s} />
                <Text
                  text={pt.label ? "+" : "−"}
                  fontSize={12 / s}
                  fontStyle="bold"
                  fill="#ffffff"
                  width={14 / s}
                  height={14 / s}
                  offsetX={7 / s}
                  offsetY={7 / s}
                  align="center"
                  verticalAlign="middle"
                />
              </Group>
            ))}
        </Group>

        <Transformer
          ref={trRef}
          rotateEnabled={false}
          flipEnabled={false}
          keepRatio={false}
          ignoreStroke
          anchorSize={9}
          borderStroke="#d23f0a"
          anchorStroke="#d23f0a"
          boundBoxFunc={(oldBox, newBox) => {
            // newBox is in screen coords; reject resizes that leave the image or invert the box.
            const tl = screenToImage({ x: newBox.x, y: newBox.y }, view);
            const br = screenToImage({ x: newBox.x + newBox.width, y: newBox.y + newBox.height }, view);
            const tol = 0.5;
            if (tl.x < -tol || tl.y < -tol || br.x > imgW + tol || br.y > imgH + tol) return oldBox;
            if (br.x - tl.x < MIN_SIZE_PX || br.y - tl.y < MIN_SIZE_PX) return oldBox; // same minimum as the server
            return newBox;
          }}
        />
      </Layer>
    </Stage>
  );
}

/** Vertex handles (drag to move; Alt/right-click to delete) and edge midpoints (click to insert). */
function PolygonHandles(props: {
  points: Polygon;
  scale: number;
  color: string;
  dragBound: (pos: Konva.Vector2d) => Konva.Vector2d;
  onMove: (pts: Polygon) => void;
  onCommit: (pts: Polygon) => void;
}) {
  const { points, scale: s } = props;
  const replace = (i: number, x: number, y: number): Polygon => points.map((pt, j) => (j === i ? [x, y] : pt));
  return (
    <>
      {points.map(([x, y], i) => {
        const [nx, ny] = points[(i + 1) % points.length];
        return (
          <Circle
            key={`m${i}`}
            x={(x + nx) / 2}
            y={(y + ny) / 2}
            radius={3.5 / s}
            fill="#ffffff"
            opacity={0.6}
            stroke={props.color}
            strokeWidth={1 / s}
            onMouseDown={(e) => {
              if (e.evt.button !== 0) return;
              e.cancelBubble = true;
              const np: Polygon = [...points.slice(0, i + 1), [(x + nx) / 2, (y + ny) / 2], ...points.slice(i + 1)];
              props.onCommit(np);
            }}
          />
        );
      })}
      {points.map(([x, y], i) => (
        <Circle
          key={`v${i}`}
          x={x}
          y={y}
          radius={5 / s}
          fill="#ffffff"
          stroke={props.color}
          strokeWidth={2 / s}
          draggable
          dragBoundFunc={props.dragBound}
          onMouseDown={(e) => {
            e.cancelBubble = true;
            if ((e.evt.button === 2 || e.evt.altKey) && points.length > 3) {
              e.target.stopDrag();
              props.onCommit(points.filter((_, j) => j !== i));
            }
          }}
          onDragMove={(e) => {
            e.cancelBubble = true;
            props.onMove(replace(i, e.target.x(), e.target.y()));
          }}
          onDragEnd={(e) => {
            e.cancelBubble = true;
            props.onCommit(replace(i, e.target.x(), e.target.y()));
          }}
        />
      ))}
    </>
  );
}

/** Black or white text, whichever is readable on the label color. */
function textColorOn(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? "#000000" : "#ffffff";
}
