# User guide

## 1. Create a project and its labels
1. Open http://localhost:3000 and create a project.
2. In the project's **Labels** tab, add the classes you want to annotate
   (or **Import…** a JSON file or a text file with one name per line).
   Colors are picked automatically; click a swatch to change it. The order
   decides the 1–9 shortcuts.
3. Optional: next to each label, type **synonyms** for auto-label
   (comma-separated), e.g. "cigarette butt" for *cigarette* or "plastic bag,
   wrapper" for *plastic bag & wrapper*. Auto-label searches for all of them
   and reports every hit as that label.

## 2. Upload images
Drag images (JPG, PNG, WebP, TIFF, BMP) or `.zip` archives onto the drop zone
in the **Images** tab, or click it to choose files. Each file is reported as
added, skipped (already in the project) or failed (with the reason).

## 3. Annotate
Click a thumbnail to open the editor.

| Do this | How |
|---|---|
| Draw a box | **B**, then drag |
| Draw a polygon | **P**, click points, close with a click on the first point, **Enter**, or double-click |
| Set the label | **1–9** or click a label in the sidebar (applies to the selected shape and to new ones) |
| Select / move / resize | **V**, click a shape, drag it or its handles |
| Edit polygon points | drag a vertex · click an edge midpoint to add · Alt/right-click a vertex to remove |
| Delete | **Delete** / **Backspace**, or ✕ in the list |
| Undo / redo | **Ctrl/⌘+Z** / **Ctrl/⌘+Shift+Z** (or Ctrl+Y) |
| Zoom / pan / fit | mouse wheel / space+drag or drag empty area / **F** |
| **Smart (AI) segmentation** | **S**, click the object (Alt/right-click = "not this", drag = box around it), then press **1–9** to accept it with that label (Enter = current label; add Shift to keep only the box). Backspace removes the last click, Esc discards |
| **Auto-label by name (AI)** | **A** (or *By name*). Dashed suggestions appear for your label names and synonyms. Move the confidence slider (default 0.05) to show more/fewer. **Enter** accepts the selected (or best) one as a box, **Shift+Enter** as a SAM mask, **Delete** rejects, **Tab** goes to the next; or use Accept all / Reject all |
| **Find more like this (AI)** | **E** (or *Like my examples*). Uses the boxes you already drew in *other* images of the project as visual examples, best for things that are hard to name (e.g. a rendering glitch). Only labels with at least one example are searched |
| **Project model (AI)** | *Project model* button, once trained (see below): the detector trained on this project's finished images finds the labels it learned from at least 5 examples; every other label is searched by its name, so nothing is left out |
| **Box → outline (AI)** | **O** turns the selected box into an exact outline (SAM); **Shift+O** or *Outline N boxes* above the annotation list does it for every box of the image, ⬡ in the list for one. A box stays a box if SAM's outline doesn't fill it. One **Ctrl/⌘+Z** undoes it |
| Small objects | Tick *Small objects (slower)* in the auto-label panel: also searches 4 zoomed-in parts of the image (~5× slower) |
| Wrong label on things you have no label for (a car suggested as "bus") | *Ignore other objects* (on automatically when most labels are everyday objects): common objects are searched too, but hidden, so they don't get forced into your labels. Best fix: add the missing label (e.g. `car`) |
| Learned thresholds | Tick *Learned thresholds*: each label uses its own confidence threshold, learned from your accept/reject decisions (after ~20 decisions per label) |
| Previous / next image | **←** / **→** |
| Mark image done | **D** |
| All shortcuts | **?** |

Work is saved automatically (see the status pill in the sidebar). **Ctrl/⌘+S**
saves immediately. If a save fails, the reason is shown under the pill with a
**Retry** button.

**Quality checks while you annotate:**
- **Minimum size:** boxes and polygons must be at least **4 × 4 px** (in image
  pixels). Smaller shapes are refused with a message ("Not added: Box is only
  3 × 40 px…"); resizing stops at 4 px; a vertex edit that would shrink a
  polygon below the minimum is undone. Thin polygon slivers are refused too.
  The server enforces the same rule. Annotations saved before this rule stay
  as they are until you change their shape.
- **Possible duplicate:** if a new annotation overlaps an existing one with the
  **same label** by IoU > 0.5, both are outlined in dashed amber and a bar asks
  *Same object?* — **Yes, remove the new one** or **No, keep both** (Esc).
- **Slow AI requests** show a seconds counter ("Segmenting… 5 s", "Detecting…
  5 s"); requests that get no answer give up with a clear message (60 s for
  SAM, 120 s for preparing an image and for auto-label).

**Smart tool tips:** keep clicking to correct the outline. Each click refines
the previous result (the model remembers its last mask), and a new result that
contradicts your clicks is rejected automatically.

### Project model (Settings tab)
Once at least 8 annotated images are marked **done**, *Train project model*
fine-tunes a small detector (YOLO11n) on them in the background (a few minutes
on a CPU; progress is shown). Afterwards the editor's auto-label panel offers a
*Project model* button. Retrain after annotating more images or changing labels.

Tick **Retrain automatically** and you never have to press the button: the
model trains by itself when 8 images are done, then again every 10 more. It
runs at low priority on half the CPU, so you can keep annotating; the editor
tells you when marking an image done started a run.

### Smart tools

Above the image grid (Images tab):

| Tool | What it does |
|---|---|
| **Label this one next →** | Opens the unfinished image the AI would learn most from: the one least like the images you have finished and, once a project model exists, where it is most unsure. In the editor: **Smart next ⇢** or **N**. In tests this gave a clearly better project model after the first 16 images; later it is about as good as random order, so from 24 finished images on every second suggestion is a random image (the reason shown says so). |
| **Search** | Type what you are looking for ("beach", "a car at night"); the images are ranked by how well they match. Works for any language CLIP knows well (English is best). |
| **Find near-duplicates** | Pairs of images that look almost the same (exact copies are already refused at upload). *strict / normal / loose* changes how similar they must be; *Delete the second* removes one. |
| **Check my labels** | The mistake finder (needs a project model): lists finished images where the model confidently disagrees with your annotations: a *possibly missed* object, a *label that may be wrong*, or a *box that may not fit*. *Open image* shows the issues in the editor, each with a one-click fix (*Add this box*, *Change to …*, *Use the model's box*) or *It's fine*. Only labels with at least 5 training boxes are checked. On images the model was trained on it may have learned your mistake, so it finds fewer there; train, annotate more, then check. |

In the editor, selecting a shape shows **AI thinks this is: bottle 82 % …**:
CLIP compares the shape with your label names and with the boxes you already
drew of each label; click a suggestion to change the label. The *Mistake
finder* panel in the sidebar checks the current image.

The first search / duplicate check / next-image request of a project computes
an image fingerprint for every image (about 25 ms each); after that they are
instant. Search and near-duplicates also work in manual mode; the other smart
tools are AI help and are off there.

## 4. Manual vs assisted mode and the interaction log
Every time you open an image, the editor logs an *editing session*: active
time, clicks, key presses, shapes drawn / edited / deleted, undos, and what
happened to AI help (SAM clicks and accepts, auto-label suggestions shown,
accepted and rejected). Active time pauses when the browser tab is hidden and
counts at most 30 s for any pause between two actions.

**Project → Settings → Annotation mode:**

| Mode | Effect |
|---|---|
| Assisted (default) | Smart tool and auto-label available |
| Manual | All AI tools hidden in the editor and refused by the server; the sidebar shows "Manual mode · AI tools off" |

To measure the effort the AI saves: annotate comparable, *unannotated* images
once in Manual mode and once in Assisted mode (e.g. two projects with the same
labels), then compare in **Export → Interaction log** or run
`docker compose run --rm backend python -m eval.effort_analysis --project <manual id> --project <assisted id>`
(full protocol for a user test: `eval/USER_STUDY.md`).
Each image should be worked on in one mode only; images edited in both modes
are reported as "mixed" and left out.

Downloads: **per-image CSV** (effort summed per image + final annotations by
source) and **sessions CSV** (raw log, one row per editing session).

## 5. Export
Open the project's **Export** tab, pick a format, optionally tick
**Only images marked done** or untick **Include image files**, and click
**Download**. The panel shows how many images and annotations will be
exported and warns if a format has to convert something (e.g. YOLO detection
stores polygons as boxes).

| Format | Use it for |
|---|---|
| COCO JSON | Detectron2, MMDetection, pycocotools; boxes + polygons |
| YOLO detection | Ultralytics YOLO detection training (`yolo train data=data.yaml`) |
| YOLO segmentation | Ultralytics YOLO `-seg` models |
| Pascal VOC XML | Tools that expect one XML per image |
