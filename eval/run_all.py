"""Run the whole evaluation with one command and write eval/results/SUMMARY.md.

    docker compose run --rm backend python -m eval.run_all                 # everything (~4-5 h on a laptop CPU)
    docker compose run --rm backend python -m eval.run_all --quick         # 15 images per dataset, app models only
    docker compose run --rm backend python -m eval.run_all --project 3 --project 4   # + user-test analysis

Steps: download/prepare datasets (skipped if present) -> SAM click simulation
-> detector mAP -> combined, copy-paste, smart tools (not with --quick) -> effort analysis (only with --project) -> SUMMARY.md.
"""

from __future__ import annotations

import argparse
import time

from eval import active_eval, clip_eval, combined_eval, copypaste_eval, detector_eval, label_check_eval, download_data, effort_analysis, sam_eval, summary
from eval.common import DATA, DATASETS, log, setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="15 images per dataset, only the app's default models")
    ap.add_argument("--sam-models", default=None, help=f"default: {sam_eval.DEFAULT_MODELS}")
    ap.add_argument("--detectors", default=None, help=f"default: {detector_eval.DEFAULT_MODELS}")
    ap.add_argument("--project", type=int, action="append", default=[], help="user-test project ids")
    ap.add_argument("--url", default="http://backend:8000")
    args = ap.parse_args()

    t0 = time.perf_counter()
    missing = [d for d in DATASETS if not (DATA / d / "annotations.json").exists()]
    if missing:
        log.info("== Preparing datasets: %s", ", ".join(missing))
        download_data.main(["--only", ",".join(missing)])

    limit = ["--max-images", "15"] if args.quick else []
    sam_models = args.sam_models or (sam_eval.DEFAULT_MODELS.split(",")[0] if args.quick else sam_eval.DEFAULT_MODELS)
    detectors = args.detectors or (detector_eval.DEFAULT_MODELS.split(",")[0] if args.quick else detector_eval.DEFAULT_MODELS)

    log.info("== SAM click simulation (%s)", sam_models)
    sam_eval.main(["--models", sam_models, *limit])
    log.info("== Detector mAP (%s)", detectors)
    detector_eval.main(["--models", detectors, *limit])
    if not args.quick:  # trains one small model per dataset (~5-10 min each on a CPU)
        log.info("== Combined auto-label (project model + label names)")
        combined_eval.main([])
        log.info("== Copy-paste augmentation for the project model")
        copypaste_eval.main([])
        log.info("== Smart tools: label suggestion, text search, near-duplicates (CLIP)")
        clip_eval.main([])
        log.info("== Mistake finder on deliberately broken labels")
        label_check_eval.main([])
        log.info("== Label this one next vs random order (~2 h)")
        active_eval.main([])
    if args.project:
        log.info("== Effort analysis (projects %s)", args.project)
        effort_analysis.main(["--url", args.url, *[a for p in args.project for a in ("--project", str(p))]])
    summary.main()
    log.info("== Done in %.1f min", (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
