# User test: manual vs assisted annotation

Goal: measure how much effort the AI saves **without** making annotations
worse (brief 6.3). Each participant annotates two comparable image sets, one
with the AI tools switched off (manual) and one with them on (assisted). The
app logs time, clicks and key presses per image (Phase 7); the results are
compared with the datasets' ground truth.

## 1. Prepare the image sets (once)

```bash
docker compose run --rm backend python -m eval.user_study --per-domain 5
```

This creates `eval/user_study/`:
- `set_A.zip`, `set_B.zip`: 15 images each (5 COCO, 5 TACO, 5 game), split so
  both sets have a similar number of objects;
- `labels.txt`: the classes that occur in those images;
- `sets.csv`: which image is in which set.

## 2. Counterbalanced order

Learning effects (the second set always feels easier) and set difficulty must
not favour one mode. Rotate participants through four orders (use a multiple
of 4 participants if you can, at least 4):

| Participant | First | Second |
|---|---|---|
| P1, P5, … | A manual | B assisted |
| P2, P6, … | B manual | A assisted |
| P3, P7, … | A assisted | B manual |
| P4, P8, … | B assisted | A manual |

## 3. For each participant

1. Create two projects, e.g. `P1 A manual` and `P1 B assisted`.
2. In each: **Labels → Import…** `labels.txt`; **Images** → drop the set's zip;
   **Settings → Annotation mode** → Manual or Assisted.
3. Give a 3-minute demo of the tools on a *different* image (not counted):
   box, polygon, and in assisted mode the Smart tool (S) and auto-label (A).
4. Same instruction for both sessions:
   > Outline every object of the listed classes that is at least about 3 cm on
   > screen at "fit" zoom, as accurately as you reasonably can, with a polygon
   > (in assisted mode you may use any tool). Then mark the image done (D) and
   > go to the next (→).
5. Note the participant number and order; nothing else about the person is
   recorded.

## 4. Analyse

```bash
docker compose run --rm backend python -m eval.effort_analysis --project 5 --project 6 --project 7 --project 8
```

(all user-test project ids). It writes `eval/results/effort_images.csv`,
`effort_summary.csv` and `effort_by_mode.png`, and `python -m eval.summary`
adds the table to `SUMMARY.md`.

Reported per mode: time per image, time per object, clicks + keys per object,
annotation quality (mean IoU of the true objects ≥ 32 × 32 px, recall at IoU
0.5), with a two-sided Mann–Whitney U test on the per-image values and the
rank-biserial effect size.

**Limitations to state in the report:** few participants (often fellow
students, not professional annotators); per-image tests treat images as
independent although the same person did several; the instruction "outline
every object" favours polygons, where SAM helps most.
