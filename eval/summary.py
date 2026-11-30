"""Build eval/results/SUMMARY.md from the CSV files the other scripts wrote.

The tables are meant to be copied straight into the report.
    docker compose run --rm backend python -m eval.summary
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import platform
from pathlib import Path

from eval.common import DATA, DOMAIN, FAILURES, RESULTS, available_datasets, load_dataset

APP_SAM = "sam2.1_t.pt"  # the app's defaults (docker-compose.yml)
APP_DET = "yolov8s-worldv2.pt"


def read(name: str) -> list[dict]:
    p = RESULTS / name
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f(v, d: int = 3) -> str:
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "–"


def pct(v) -> str:
    try:
        return f"{100 * float(v):.1f}"
    except (TypeError, ValueError):
        return "–"


def model_short(m: str) -> str:
    return m.removesuffix(".pt")


def datasets_section() -> str:
    rows = []
    for name in available_datasets():
        ds = load_dataset(name)
        anns = [a for a in ds.coco.dataset["annotations"] if not a.get("iscrowd")]
        lic = {}
        with open(DATA / name / "sources.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lic[r["license"]] = lic.get(r["license"], 0) + 1
        top = ", ".join(f"{k or '?'} ({v})" for k, v in sorted(lic.items(), key=lambda kv: -kv[1])[:3])
        rows.append([name, DOMAIN[name], len(ds.image_ids), len(anns), len(ds.categories()), top])
    return "## Datasets\n\nSource, license and citation of every dataset: `eval/DATASETS.md`; per image: " \
           "`eval/data/<name>/sources.csv`.\n\n" + table(
               ["dataset", "domain", "images", "objects", "classes present", "image licenses (count)"], rows)


def sam_section() -> str:
    s = read("sam_summary.csv")
    if not s:
        return "## Click-to-segment (SAM)\n\n_Not run yet._"
    models = list(dict.fromkeys(r["model"] for r in s))
    app = APP_SAM if APP_SAM in models else models[0]
    rows = [[r["dataset"], r["objects"], f(r["miou_1"]), f(r["miou_3"]), f(r["miou_5"]), f(r["noc85"], 2),
             f(r["noc90"], 2), r["fail85_pct"], f(r["box_iou"]), f(r["raw_miou_1"]), r["click_ms_median"],
             r["embed_ms_median"]] for r in s if r["model"] == app]
    out = [
        "## Click-to-segment (SAM)",
        "",
        f"App model: **{model_short(app)}**. Simulated user (first click at the point deepest inside the object, "
        "then each click at the deepest point of the larger error region, up to 20). IoU of the *saved polygon* "
        "against the true mask; objects ≥ 32×32 px, ≤ 5 per image.",
        "",
        table(["dataset", "objects", "mIoU@1", "mIoU@3", "mIoU@5", "NoC@85", "NoC@90", "never 0.85 (%)",
               "box-prompt IoU", "raw mask mIoU@1", "click ms", "encode ms"], rows),
        "",
        "![IoU vs clicks](sam_iou_vs_clicks.png)",
        "",
        "`sam2.1_t.pt:plain` = the behaviour before Phase 9b (all clicks re-sent, no mask memory); "
        "`sam2.1_t.pt` = the app now (previous mask fed back, last 8 clicks, consistency guard, cleanup). "
        "Click / encode times in this run were measured while other evaluations shared the CPU; "
        "see eval/results/sam_speed.csv for clean timings (~50 ms per click, ~0.7 s per image).",
    ]
    if len(models) > 1:
        rows = [[model_short(r["model"]), r["dataset"], f(r["miou_1"]), f(r["miou_5"]), f(r["noc85"], 2),
                 f(r["box_iou"]), r["click_ms_median"], r["embed_ms_median"]] for r in s]
        out += ["", "### SAM variants", "",
                table(["model", "dataset", "mIoU@1", "mIoU@5", "NoC@85", "box IoU", "click ms", "encode ms"], rows)]
    # Simulated effort: manual polygon vertices vs SAM clicks (app model).
    rows = []
    for r in s:
        if r["model"] != app:
            continue
        manual, sam = float(r["manual_vertices_85"]), float(r["noc85"])
        rows.append([r["dataset"], f(manual, 1), f(sam, 2), f"{1 - sam / manual:+.0%}" if manual else "–",
                     f(r["manual_vertices_90"], 1), f(r["noc90"], 2)])
    out += ["", "### Simulated effort: clicks to outline one object", "",
            "Manual = fewest polygon vertices that outline the object with IoU ≥ 0.85 / 0.90 "
            "(Douglas–Peucker on the true outline: a perfect, tireless human). SAM = NoC from the table above. "
            "Each click of a human is also slower (precise placement on the edge) than a SAM click (anywhere inside).",
            "",
            table(["dataset", "manual clicks @0.85", "SAM clicks @0.85", "clicks saved", "manual @0.90", "SAM @0.90"], rows)]
    return "\n".join(out)


def detector_section() -> str:
    s = read("detector_summary.csv")
    if not s:
        return "## Auto-label (open-vocabulary detection)\n\n_Not run yet._"
    rows = [[model_short(r["model"]), r["dataset"], r["images"], r["objects"], r["classes"], f(r["map50"]),
             f(r["map50_95"]), f(r["precision_at_0.30"]), f(r["recall_at_0.30"]), r["infer_ms_median"]] for r in s]
    out = ["## Auto-label (open-vocabulary detection)", "",
           "The dataset's class names are the only text prompts (as in the app). Boxes, pycocotools; "
           "precision / recall at the app's default slider value 0.30 and IoU 0.5.", "",
           table(["model", "dataset", "images", "objects", "classes", "mAP@0.5", "mAP@0.5:0.95",
                  "precision@0.30", "recall@0.30", "ms / image"], rows)]
    out += improvements_tables(s)
    out += combined_table()
    out += copypaste_table()
    per = read("detector_per_class.csv")
    if per:
        app = APP_DET if any(r["model"] == APP_DET for r in s) else s[0]["model"]
        out += ["", f"### Per class ({model_short(app)}): best and worst 5 per dataset (classes with ≥ 3 objects)"]
        for name in dict.fromkeys(r["dataset"] for r in per):
            rs = sorted((r for r in per if r["model"] == app and r["dataset"] == name and int(r["objects"]) >= 3),
                        key=lambda r: -float(r["ap50"]))
            if not rs:
                continue
            pick = rs[:5] + ([None] if len(rs) > 10 else []) + rs[-5:] if len(rs) > 10 else rs
            out += ["", f"**{name}**", "", table(["class", "objects", "AP@0.5", "AP@0.5:0.95"],
                    [["…", "", "", ""] if r is None else [r["category"], r["objects"], f(r["ap50"]), f(r["ap"])] for r in pick])]
    return "\n".join(out)


def improvements_tables(s: list[dict]) -> list[str]:
    """Phase 9b comparison tables (variants of the same detector or alternatives)."""
    by = {(r["model"], r["dataset"]): r for r in s}
    datasets = list(dict.fromkeys(r["dataset"] for r in s))
    out = []

    def row(label: str, key: str) -> list:
        return [label, *[f(by[(key, d)]["map50"]) if (key, d) in by else "–" for d in datasets]]

    full = [row("label names (app default)", APP_DET), row("+ synonyms (eval/prompts/*.json)", f"{APP_DET}:syn"),
            row("+ small-object tiles (~5x time)", f"{APP_DET}:tiles")]
    if any(c != "–" for r in full[1:] for c in r[1:]):
        out += ["", "### Auto-label improvements: all images (mAP@0.5)", "",
                table(["variant", *datasets], full)]
    half = [row("label names (text)", f"{APP_DET}:half"), row("visual examples, 5 per class (YOLOE-26s)", "yoloe-26s-seg.pt:examples"),
            row("project model: YOLO11n trained on the other half", "yolo11n.pt:project")]
    if any(c != "–" for r in half[1:] for c in r[1:]):
        out += ["", "### Learning from the user's own boxes: test half (mAP@0.5)", "",
                "Every second image is the test set; examples / training data come only from the other half.", "",
                table(["variant", *datasets], half),
                "", "COCO caveat: YOLO11n starts from COCO-trained weights, so its COCO number is not a fair test."]
    return out


def combined_table() -> list[str]:
    """Phase 9c: project model for well-trained classes, label names for the rest."""
    rows = read("combined_summary.csv")
    if not rows:
        return []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    by = {(r["rule"], r["dataset"]): r for r in rows}
    rules = list(dict.fromkeys(r["rule"] for r in rows))
    from app.services.project_model import CLASS_MIN_BOXES

    app = f"switch>={CLASS_MIN_BOXES}"  # the app's current rule

    def cell(rule: str, d: str) -> str:
        r = by.get((rule, d))
        return f"{f(r['map50'])} ({r['classes_project']}/{r['classes']})" if r else "–"

    names = {"text": "label names only", "project": "project model only"}
    table_rows = [[("**" + names.get(rule, rule) + " (app)**") if rule == app else names.get(rule, rule),
                   *[cell(rule, d) for d in datasets]] for rule in rules]
    return ["", "### Combined: project model + label names (test half, mAP@0.5)", "",
            "switch>=N: a class uses the project model if it had at least N training boxes, otherwise its name; "
            "union>=N: classes below N get both detectors' boxes. In brackets: classes served by the project model. "
            "Same split and models as the table above; `eval/combined_eval.py`.", "",
            table(["rule", *datasets], table_rows)]


def copypaste_table() -> list[str]:
    """Copy-paste augmentation for the project model (eval/copypaste_eval.py)."""
    rows = read("copypaste_summary.csv")
    if not rows:
        return []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    by = {(r["variant"], r["dataset"]): r for r in rows}
    names = {"none": "no copy-paste", "outlines": "copy-paste, outlines", "rectangles": "**copy-paste, boxes as rectangles (app)**"}
    table_rows = [[names.get(v, v), *[f(by[(v, d)]["map50"]) if (v, d) in by else "–" for d in datasets]]
                  for v in dict.fromkeys(r["variant"] for r in rows)]
    return ["", "### Project model with copy-paste augmentation (test half, mAP@0.5)", "",
            "Same split and training as above; during training objects are cut out (along their true outline, or as "
            "their box) and pasted mirrored into the same image (Ghiasi et al., CVPR 2021; Ultralytics `copy_paste`, fraction "
            "0.5). \"–\": the dataset has no outlines. `eval/copypaste_eval.py`.", "",
            table(["variant", *datasets], table_rows)]


def smart_tools_section() -> str:
    """Phase 9e: label suggestion, text search, near-duplicates, label-this-next, mistake finder."""
    out = ["## Smart tools (CLIP and the project model)"]
    ls = read("label_suggest.csv")
    if ls:
        datasets = list(dict.fromkeys(r["dataset"] for r in ls))
        variants = list(dict.fromkeys(r["variant"].split(" (")[0] for r in ls))
        by = {(r["variant"].split(" (")[0], r["dataset"]): r for r in ls}
        rows = [[v, *[f"{f(by[(v, d)]['top1'])} / {f(by[(v, d)]['top3'])}" if (v, d) in by else "–" for d in datasets]]
                for v in variants]
        auto = {r["dataset"]: r["variant"].split(" (")[1].rstrip(")") for r in ls if r["variant"].startswith("auto")}
        out += ["", "### Label suggestion: which label for a drawn box? (top-1 / top-3 accuracy, test half)", "",
                "CLIP crop vs label names, plus K = 10 example boxes per label from the other half (Tip-Adapter "
                "style weight alpha). The app chooses the weight per project by leave-one-out on its own examples "
                "(`app/services/label_suggest.py`); chosen: " + ", ".join(f"{d}: {a}" for d, a in auto.items()) + ".", "",
                table(["variant", *datasets], rows)]
    ts = read("text_search.csv")
    if ts:
        rows = []
        for d in dict.fromkeys(r["dataset"] for r in ts):
            rs = [r for r in ts if r["dataset"] == d]
            mean = lambda k: sum(float(r[k]) for r in rs) / len(rs)  # noqa: E731
            rows.append([d, len(rs), f(mean("p_at_10")), f(mean("ap")), f(mean("random_precision"))])
        out += ["", "### Text search (query = \"a photo of <class>.\")", "",
                table(["dataset", "queries", "precision@10", "mean AP", "random order (share of images)"], rows)]
    nd = read("near_duplicate_thresholds.csv")
    if nd:
        datasets = list(dict.fromkeys(r["dataset"] for r in nd))
        by = {(r["threshold"], r["dataset"]): r for r in nd}
        rows = [[t, *[f"{pct(by[(t, d)]['copies_found'])} % / {by[(t, d)]['false_pairs']}" for d in datasets]]
                for t in dict.fromkeys(r["threshold"] for r in nd)]
        out += ["", "### Near-duplicates: edited copies found / false pairs among different images", "",
                "Copy = resized to 50 %, JPEG quality 40, 5 % crop, 15 % brighter (a hard case). App default 0.92.", "",
                table(["CLIP similarity ≥", *datasets], rows)]
    al = read("active_learning.csv")
    if al:
        out += ["", "### Label this one next vs random order (project model mAP@0.5 on the test half)", "",
                "Mean over starting seeds; both orders start from the same 8 random images; the model is retrained "
                "every 8 images (`eval/active_eval.py`).", ""]
        rows = []
        for d in dict.fromkeys(r["dataset"] for r in al):
            for n in sorted({int(r["images"]) for r in al if r["dataset"] == d}):
                def m(strategy):
                    v = [float(r["map50"]) for r in al if r["dataset"] == d and int(r["images"]) == n
                         and r["strategy"] in (strategy, "both")]
                    return f(sum(v) / len(v)) if v else "–"
                rows.append([d, n, m("random"), m("smart"), m("mixed")])
        out += ["Smart only = pure diversity + uncertainty ranking; app = smart, then every second pick random from "
                "24 finished images on (`next_image.MIX_AFTER`).", "",
                table(["dataset", "images labelled", "random order", "smart only", "app (smart, then mixed)"], rows), "",
                "![active learning](active_learning.png)"]
    lc = read("label_check.csv")
    if lc:
        rows = [[r["dataset"], r["split"], r["min_score"], r["mistakes"], r["issues"], f(r["recall"], 2),
                 f(r["precision"], 2), f(r["recall_missed"], 2), f(r["recall_wrong_label"], 2),
                 f(r["recall_loose_box"], 2), f(r["recall_at_budget"], 2)] for r in lc]
        out += ["", "### Mistake finder on deliberately broken labels (10 % of objects)", "",
                "Model trained on the broken training half. In-sample = images it was trained on; out-of-sample = "
                "the broken test half. Budget = review as many issues as there are mistakes (`eval/label_check_eval.py`).", "",
                table(["dataset", "images", "min score", "mistakes", "issues", "recall", "precision", "missed",
                       "wrong label", "loose box", "recall @ budget"], rows)]
    return "\n".join(out) if len(out) > 1 else ""


def effort_section() -> str:
    s = read("effort_summary.csv")
    if not s:
        return ("## Effort saved (user test)\n\n_Not run yet: run the user test (`eval/USER_STUDY.md`), then_\n"
                "`docker compose run --rm backend python -m eval.effort_analysis --project <id> --project <id>`.")
    rows = [[r["metric"], r["manual_n"], r["manual_median"], r["assisted_n"], r["assisted_median"],
             r.get("assisted_vs_manual", "–"), r.get("p_value", "–"), r.get("effect_r", "–")] for r in s]
    return "\n".join(["## Effort saved (user test)", "",
                      "Per image, medians; two-sided Mann–Whitney U on per-image values; r = rank-biserial "
                      "effect size (negative: assisted values are lower).", "",
                      table(["metric", "manual n", "manual", "assisted n", "assisted", "change", "p", "r"], rows),
                      "", "![effort by mode](effort_by_mode.png)"])


def failures_section() -> str:
    files = sorted(FAILURES.glob("*.png")) if FAILURES.exists() else []
    if not files:
        return ""
    lines = ["## Failure cases", "",
             "Generated automatically. SAM: worst IoU after 3 clicks (green = truth, red = result, dots = clicks). "
             "Detector: images with the most missed objects at 0.30 (green = truth, red = detections).", ""]
    lines += [f"- [{p.name}](failures/{p.name})" for p in files]
    return "\n".join(lines)


def main() -> None:
    cpu = platform.processor() or platform.machine()
    header = (f"# Evaluation summary\n\nGenerated {dt.datetime.now():%Y-%m-%d %H:%M} by `python -m eval.run_all` "
              f"on {cpu}, {os.cpu_count()} CPU threads, CPU only (no GPU). "
              "Re-running the scripts regenerates every number and figure here.")
    parts = [header, datasets_section(), sam_section(), detector_section(), smart_tools_section(), effort_section(),
             failures_section()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    Path(RESULTS / "SUMMARY.md").write_text("\n\n".join(p for p in parts if p) + "\n")
    print(f"Wrote {RESULTS / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
