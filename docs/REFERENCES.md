# References

Every model, library and dataset used, with citation and license.
Versions are those pinned in `backend/requirements*.txt` and `frontend/package.json`.

## Libraries

| Library | Version | Use | License |
|---|---|---|---|
| FastAPI | 0.165.0 | REST API | MIT |
| Uvicorn | 0.54.0 | ASGI server | BSD-3-Clause |
| Pydantic / pydantic-settings | 2.14.4 / 2.16.3 | Validation, settings | MIT |
| SQLAlchemy | 2.1.9 | ORM | MIT |
| Alembic | 1.20.1 | DB migrations | MIT |
| psycopg | 3.3.9 | PostgreSQL driver | LGPL-3.0 |
| Pillow | 13.0.0 | Image decoding, EXIF, thumbnails | MIT-CMU (HPND) |
| NumPy | 2.4.6 | 16-bit intensity normalization | BSD-3-Clause |
| pycocotools | 2.0.11 | COCO API: export validation, mAP evaluation | BSD-2-Clause |
| PyYAML | 6.0.4 | Writing YOLO `data.yaml` | MIT |
| PyTorch | 2.15.0 (CPU build) | Deep-learning runtime | BSD-3-Clause (+ bundled licences) |
| torchvision | 0.29.2 | Vision ops used by Ultralytics | BSD-3-Clause |
| Ultralytics | 8.4.220 | SAM / SAM 2 / YOLO model wrappers | **AGPL-3.0** |
| OpenCV (opencv-python) | 5.1.0 | Mask contours, image ops | Apache-2.0 |
| clip (Ultralytics fork of OpenAI CLIP), commit `7ffa84b` | 1.0 | Text tokenizer/encoder for YOLO-World / YOLOE | AGPL-3.0 (fork of MIT-licensed OpenAI CLIP) |
| ftfy / regex | 6.3.1 / 2026.11.9 | CLIP tokenizer dependencies | Apache-2.0 |
| Matplotlib | 3.11.2 (installed with Ultralytics) | Evaluation plots | Matplotlib License (PSF-style) |
| pytest | 9.2.0 | Tests | MIT |
| httpx2 | 2.16.2 | HTTP client for FastAPI's TestClient | BSD-3-Clause |
| PostgreSQL | 17 | Database | PostgreSQL License |
| nginx | 1.30 | Gateway / reverse proxy | BSD-2-Clause |
| Next.js | 16.4.6 | Frontend framework | MIT |
| React | 19.3.1 | UI library | MIT |
| Tailwind CSS | 4.3.5 | Styling | MIT |
| TypeScript | 5.9.3 | Typed JavaScript | Apache-2.0 |
| Konva | 10.11.0 | 2D canvas drawing (editor) | MIT |
| react-konva | 19.3.2 | React bindings for Konva | MIT |
| Vitest | 5.1.2 | Frontend unit tests | MIT |

## Dataset formats

- **COCO:** Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV. Format: https://cocodataset.org/#format-data
- **Pascal VOC:** Everingham, M. et al. (2010). *The PASCAL Visual Object Classes (VOC) Challenge.* IJCV 88(2).
- **YOLO (Ultralytics) dataset format:** https://docs.ultralytics.com/datasets/detect/ and https://docs.ultralytics.com/datasets/segment/

## Models

| Model | Use | Weights | Licence |
|---|---|---|---|
| **SAM 2.1-tiny** (`sam2.1_t.pt`, default) | Click-to-segment | 78 MB, via Ultralytics assets | Apache-2.0 (Meta) |
| SAM 2.1-small (`sam2.1_s.pt`) | Alternative (benchmarked) | 92 MB | Apache-2.0 (Meta) |
| MobileSAM (`mobile_sam.pt`) | Alternative (benchmarked) | 41 MB | Apache-2.0 |
| **YOLO-World v2-s** (`yolov8s-worldv2.pt`, default) | Auto-label (open-vocabulary detection) | 26 MB | GPL-3.0 (Tencent AILab) / AGPL-3.0 (Ultralytics weights) |
| CLIP ViT-B/32 | Text encoder for YOLO-World; image/text embeddings for search, near-duplicates, label suggestion and "label this one next" (same weights file) | 338 MB | MIT (OpenAI) |
| YOLOE-26s-seg (`yoloe-26s-seg.pt`) | "Find more like this": visual-prompt embeddings from the user's boxes (loaded on first use; no text encoder needed) | 31 MB | AGPL-3.0 (Ultralytics) |
| YOLOE-11s-seg | Alternative detector (benchmarked) | 28 MB | AGPL-3.0 (Ultralytics) |
| YOLO11n (`yolo11n.pt`) | Starting point for the per-project fine-tuned detector | 5.4 MB | AGPL-3.0 (Ultralytics) |

- Ravi, N. et al. (2024). *SAM 2: Segment Anything in Images and Videos.* arXiv:2408.00714. https://github.com/facebookresearch/sam2
- Kirillov, A. et al. (2023). *Segment Anything.* ICCV. arXiv:2304.02643.
- Zhang, C. et al. (2023). *Faster Segment Anything: Towards Lightweight SAM for Mobile Applications* (MobileSAM). arXiv:2306.14289.
- Cheng, T. et al. (2024). *YOLO-World: Real-Time Open-Vocabulary Object Detection.* CVPR. arXiv:2401.17270.
- Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML. arXiv:2103.00020.
- Wang, A. et al. (2025). *YOLOE: Real-Time Seeing Anything.* arXiv:2503.07465.
- Vasu, P. K. A. et al. (2024). *MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training.* CVPR.
- Jocher, G., Qiu, J., Chaurasia, A. *Ultralytics YOLO* (2023–). https://github.com/ultralytics/ultralytics (AGPL-3.0).
- Jocher, G., Qiu, J. *Ultralytics YOLO11* (2024). https://docs.ultralytics.com/models/yolo11/ (AGPL-3.0).

**Methods behind the Phase 9b improvements**
- Mask feedback and ≤ ~9 training clicks: Kirillov et al. (2023), *Segment Anything*, Sec. 7.1 / App. A (iterative training with the previous mask logits as a prompt).
- SAM's instability over many clicks: *FocSAM: Delving Deeply into Focused Objects in Segmenting Anything* (2024), arXiv:2405.18706; *SAM-REF* (CVPR 2025), arXiv:2408.11535.
- Tiled ("slicing aided") inference for small objects: Akyon, F. C., Altinuc, S. O., Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection.* ICIP. arXiv:2202.06934 (our tiler is a simplified re-implementation; the `sahi` package is not used).
- Few-shot fine-tuning beats zero-shot open-vocabulary detection on unusual domains: *Roboflow100-VL (RF100-VL)* (2025), arXiv:2505.20612.
- Open-vocabulary detectors on waste with class names vs descriptive prompts: *Robust and Label-Efficient Deep Waste Detection* (BMVC 2025), arXiv:2508.18799.

**Licence note for the report:** Ultralytics is AGPL-3.0. Using it in this
open-source course project is fine; a closed-source commercial deployment
would need an Ultralytics enterprise licence or a different wrapper.

## Datasets

Used only to evaluate the tool (details, subsets and per-image licenses: `eval/DATASETS.md`).

| Dataset | Use | License |
|---|---|---|
| COCO val2017 (100-image subset) | Everyday photos: SAM + detector evaluation | Annotations CC BY 4.0; images under their own Flickr CC licenses |
| TACO (100-image subset, 28 super-categories) | Litter in the wild | CC BY 4.0 (code MIT) |
| Wikimedia Commons screenshots of 9 open-source games + synthetic glitches | Game screenshots | Per file: CC0 / CC BY / CC BY-SA / GPL (listed in `eval/game_sources.json`) |

- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context.* ECCV. arXiv:1405.0312.
- Proença, P. F., Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection.* arXiv:2003.06975. Data: doi:10.5281/zenodo.3587843.
- Wikimedia Commons, individual files and authors as listed in `eval/game_sources.json`; games: SuperTuxKart, 0 A.D. (Wildfire Games), Minetest/Luanti, Xonotic, Veloren, OpenTTD, Battle for Wesnoth, SuperTux, Freeciv.

## Training methods

- Copy-paste augmentation (project model): Ghiasi, G. et al. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation.* CVPR. arXiv:2012.07177. Implementation: Ultralytics `copy_paste` (https://docs.ultralytics.com/modes/train/).

## Smart-tool methods

- Few-shot label suggestion: Zhang, R. et al. (2022). *Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification.* ECCV. arXiv:2207.09519.
- Active learning ("label this one next"): Settles, B. (2009). *Active Learning Literature Survey.* University of Wisconsin–Madison, CS Tech. Report 1648; Sener, O., Savarese, S. (2018). *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR; Ash, J. T. et al. (2020). *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds* (BADGE). ICLR.
- Mistake finder: Northcutt, C. G., Jiang, L., Chuang, I. L. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR 70; Schubert, M. et al. (2024). *Identifying Label Errors in Object Detection Datasets by Loss Inspection.* WACV.

## Evaluation methods

- Interactive segmentation protocol (click simulation, NoC@85/90): Xu, N. et al. (2016). *Deep Interactive Object Selection.* CVPR; Sofiiuk, K., Petrov, I. A., Konushin, A. (2022). *Reviving Iterative Training with Mask Guidance for Interactive Segmentation* (RITM). ICIP. arXiv:2102.06583.
- mAP: COCO detection evaluation via pycocotools (https://cocodataset.org/#detection-eval).
- Polygon simplification for the simulated manual effort: Douglas, D. H., Peucker, T. K. (1973). *Algorithms for the reduction of the number of points required to represent a digitized line or its caricature.* Cartographica 10(2).
- Mann, H. B., Whitney, D. R. (1947). *On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other.* Ann. Math. Statist. 18(1). Rank-biserial effect size: Kerby, D. S. (2014). *The simple difference formula.* Comprehensive Psychology 3.
