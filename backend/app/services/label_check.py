"""'Mistake finder': compare the saved annotations of an image with the project
model's predictions and flag likely annotation mistakes.

Idea as in confident learning (Northcutt et al., "Confident Learning: Estimating
Uncertainty in Dataset Labels", JAIR 2021) and in detection label-error work
(e.g. Schubert et al., "Identifying Label Errors in Object Detection Datasets by
Loss Inspection", WACV 2024): where a trained model confidently disagrees with
a label, the label is often wrong. Three kinds, each with the model's
confidence as the ranking score:

* missed       the model sees an object (score >= min_score) that overlaps no
               annotation (IoU < MISSED_IOU): perhaps forgotten.
* wrong_label  the model confidently sees ANOTHER class on an annotated box
               (IoU >= SAME_IOU) and does not see the annotated class there.
* loose_box    the model sees the same class nearby but its box fits only
               partly (LOOSE_IOU <= IoU < GOOD_IOU): box too big, small or shifted.

Measured on deliberately broken labels with eval/label_check_eval.py.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_SCORE = 0.5
MISSED_IOU = 0.2
SAME_IOU = 0.5
LOOSE_IOU, GOOD_IOU = 0.2, 0.6
ANNOTATED_CLASS_MIN = 0.25  # the model "sees" the annotated class above this score

Box = tuple[float, float, float, float]  # x, y, w, h


@dataclass
class Issue:
    kind: str  # missed | wrong_label | loose_box
    score: float  # model confidence (ranking)
    box: Box  # the model's box
    cls: int  # the model's class
    annotation: int | None = None  # index into the annotations (None for "missed")
    iou: float | None = None


def iou(a: Box, b: Box) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def find_issues(annotations: list[tuple[int, Box]], predictions: list[tuple[int, float, Box]],
                checked: set[int] | None = None, min_score: float = MIN_SCORE) -> list[Issue]:
    """annotations: [(class, box)]; predictions: [(class, score, box)].
    `checked`: classes the model knows (others are never judged); None = all."""
    known = (lambda c: True) if checked is None else (lambda c: c in checked)
    issues: list[Issue] = []
    for k, (c, box) in enumerate(annotations):
        if not known(c):
            continue
        same = [(iou(box, pb), s, pb) for pc, s, pb in predictions if pc == c]
        sees_it = any(v >= SAME_IOU and s >= ANNOTATED_CLASS_MIN for v, s, _ in same)
        other = [(s, pc, pb, v) for pc, s, pb in predictions
                 if pc != c and known(pc) and s >= min_score and (v := iou(box, pb)) >= SAME_IOU]
        if other and not sees_it:
            s, pc, pb, v = max(other)
            issues.append(Issue("wrong_label", s, pb, pc, k, round(v, 3)))
            continue
        good = [x for x in same if x[1] >= min_score]
        fits = any(v >= GOOD_IOU and s >= ANNOTATED_CLASS_MIN for v, s, _ in same)
        if good and not fits:
            v, s, pb = max(good, key=lambda x: x[0])
            if LOOSE_IOU <= v < GOOD_IOU:
                issues.append(Issue("loose_box", s, pb, c, k, round(v, 3)))
    for pc, s, pb in predictions:
        if s >= min_score and known(pc) and all(iou(pb, box) < MISSED_IOU for _, box in annotations):
            issues.append(Issue("missed", s, pb, pc))
    # Duplicate predictions of one forgotten object: keep the most confident.
    issues.sort(key=lambda i: -i.score)
    out: list[Issue] = []
    for i in issues:
        if i.kind == "missed" and any(o.kind == "missed" and iou(o.box, i.box) >= SAME_IOU for o in out):
            continue
        out.append(i)
    return out
