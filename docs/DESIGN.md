# UI design: "Darkroom / lightbox"

The interface was designed with Claude Design (Anthropic) from a written brief
and then implemented by hand in the existing Next.js + Tailwind frontend.
Design references for ideas (not copied): 21st.dev (crisp dark mode,
micro-interactions) and prompt-motion.com (warm off-white canvas, one bold
accent, filter chips with counts, "pause previews").

**Concept.** A photographer's light table: images are prints / film frames.
- **Human vs AI is always visible:** human annotations are solid strokes; AI
  suggestions are dashed "ghost" outlines that march slowly until accepted.
  AI tools in the tool rail have dashed icons. Never colour alone.
- **Contact sheet:** the image grid is a dark film strip with sprocket holes and
  film-edge captions (`IMG 014 ▸ DONE`). Unfinished frames are shown as
  negatives (to do) or sepia (in progress); finished ones are "developed".
  Hovering a frame shows it developed.
- **Progress as film:** project progress is a strip of frames (developed /
  sepia / dark) instead of a percentage bar.
- **Type:** Bricolage Grotesque (text), IBM Plex Mono (numbers, shortcuts,
  metadata, like a lab notebook). Google Fonts, OFL licence.
- **Colour:** warm paper + ink, one safelight accent (#D23F0A light / #FF5B1F
  dark) for primary actions and the active tool; muted status pigments.
  Light ("light table") and dark ("darkroom") themes are both designed;
  the choice is remembered per browser, default follows the OS.
- **Motion** 120–600 ms: ghost march, AI "sweep" while a model works (instead of
  spinners), frames develop when done, panels rise in. A header switch pauses
  all animations; `prefers-reduced-motion` is respected.

**Implementation.** `frontend/app/globals.css` defines the tokens for both
themes and maps Tailwind's slate / indigo / red / amber / emerald / sky scales
to them, so every existing component took on the design without changing its
logic. Signature parts were rebuilt: header (`app/layout.tsx`,
`components/ThemeControls.tsx`), project cards (`app/page.tsx`), project header,
progress strip, tabs and filter chips (`app/projects/[id]/page.tsx`), contact
sheet (`components/ImageGrid.tsx`), drop zone (`components/ImageUploader.tsx`),
editor top bar, tool rail and light-table canvas (`components/editor/Editor.tsx`),
marching AI outlines (`components/editor/EditorCanvas.tsx`).

Not implemented from the design (time): the near-duplicates side drawer (the
existing panel is used), the export dialog layout, and the canvas "accept"
snap animation.
