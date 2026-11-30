/** Keyboard shortcut reference, opened with "?" or the help button. */

export const SHORTCUTS: [string, string][] = [
  ["V", "Select / move / edit tool"],
  ["B", "Bounding box tool"],
  ["P", "Polygon tool"],
  ["S", "Smart tool: click-to-segment (SAM)"],
  ["Smart: click / Alt+click or right-click / drag", "Object here / not this / box around object"],
  ["Smart: 1 – 9 (while a mask is shown)", "Accept it with that label"],
  ["Smart: Enter  ·  add Shift", "Accept with the current label  ·  as a box instead of a polygon"],
  ["Smart: Backspace  ·  Esc", "Remove last prompt  ·  discard suggestion"],
  ["A", "Auto-label: detect objects using your label names (and synonyms)"],
  ["E", "Auto-label: find more objects like the ones you drew in other images"],
  ["Suggestions: Enter  ·  Shift+Enter", "Accept selected (or best) as box  ·  as SAM-refined mask"],
  ["Suggestions: Tab / Shift+Tab  ·  Delete", "Next / previous suggestion  ·  reject it"],
  ["Suggestions: double-click", "Accept that suggestion"],
  ["O  ·  Shift+O", "Turn the selected box into an exact outline (SAM)  ·  all boxes of this image"],
  ["1 – 9", "Choose label (also relabels the selected annotation)"],
  ["Click first point / Enter / double-click", "Close polygon"],
  ["Backspace (while drawing)", "Remove last polygon point"],
  ["Esc", "Cancel drawing / deselect · keep both on a \"possible duplicate\" warning"],
  ["Delete / Backspace", "Delete selected annotation"],
  ["Alt+click or right-click a vertex", "Delete that polygon point"],
  ["Click an edge midpoint", "Insert a polygon point"],
  ["Ctrl/⌘ + Z", "Undo"],
  ["Ctrl/⌘ + Shift + Z  or  Ctrl + Y", "Redo"],
  ["Ctrl/⌘ + S", "Save now (also autosaves)"],
  ["Mouse wheel", "Zoom at cursor"],
  ["Space + drag, middle-drag, or drag empty area (select tool)", "Pan"],
  ["F", "Fit image to screen"],
  ["+ / −", "Zoom in / out"],
  ["← / →", "Previous / next image (saves first)"],
  ["D", "Toggle image done"],
  ["N", "Smart next: the unfinished image the AI would learn most from (assisted mode)"],
  ["?", "Show / hide this help"],
];

export default function ShortcutHelp({ onClose }: { onClose: () => void }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-scrim p-4" onClick={onClose}>
      <div
        role="dialog"
        aria-label="Keyboard shortcuts"
        className="max-h-[85vh] w-full max-w-xl overflow-auto rounded-lg bg-white p-5 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-lg font-semibold">Keyboard shortcuts</h2>
          <button onClick={onClose} className="text-slate-500 hover:text-slate-900" aria-label="Close">
            ✕
          </button>
        </div>
        <table className="w-full text-sm">
          <tbody>
            {SHORTCUTS.map(([k, d]) => (
              <tr key={k} className="border-t border-slate-100">
                <td className="py-1.5 pr-4 font-mono text-xs text-slate-700">{k}</td>
                <td className="py-1.5 text-slate-600">{d}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
