# Evaluation summary

Generated 2026-11-30 12:47 by `python -m eval.run_all` on aarch64, 12 CPU threads, CPU only (no GPU). Re-running the scripts regenerates every number and figure here.

## Datasets

Source, license and citation of every dataset: `eval/DATASETS.md`; per image: `eval/data/<name>/sources.csv`.

| dataset | domain | images | objects | classes present | image licenses (count) |
|---|---|---|---|---|---|
| coco | Everyday photos (COCO) | 100 | 742 | 72 | Attribution-NonCommercial-NoDerivs License (30), Attribution-NonCommercial-ShareAlike License (24), Attribution License (17) |
| taco | Litter in the wild (TACO) | 100 | 447 | 25 | CC BY 4.0 (100) |
| game | Game screenshots + glitches | 88 | 190 | 4 | GPL (33), CC BY-SA 3.0 (20), CC BY-SA 4.0 (15) |

## Click-to-segment (SAM)

App model: **sam2.1_t**. Simulated user (first click at the point deepest inside the object, then each click at the deepest point of the larger error region, up to 20). IoU of the *saved polygon* against the true mask; objects ≥ 32×32 px, ≤ 5 per image.

| dataset | objects | mIoU@1 | mIoU@3 | mIoU@5 | NoC@85 | NoC@90 | never 0.85 (%) | box-prompt IoU | raw mask mIoU@1 | click ms | encode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coco | 323 | 0.672 | 0.828 | 0.867 | 4.40 | 7.93 | 8.4 | 0.833 | 0.669 | 125.2 | 880.4 |
| taco | 125 | 0.817 | 0.907 | 0.896 | 2.50 | 3.37 | 4.8 | 0.904 | 0.818 | 130.1 | 897.1 |
| game | 190 | 0.902 | 0.941 | 0.944 | 1.19 | 1.51 | 0.0 | 0.945 | 0.904 | 161.7 | 949.2 |

![IoU vs clicks](sam_iou_vs_clicks.png)

`sam2.1_t.pt:plain` = the behaviour before Phase 9b (all clicks re-sent, no mask memory); `sam2.1_t.pt` = the app now (previous mask fed back, last 8 clicks, consistency guard, cleanup). Click / encode times in this run were measured while other evaluations shared the CPU; see eval/results/sam_speed.csv for clean timings (~50 ms per click, ~0.7 s per image).

### SAM variants

| model | dataset | mIoU@1 | mIoU@5 | NoC@85 | box IoU | click ms | encode ms |
|---|---|---|---|---|---|---|---|
| sam2.1_t | coco | 0.672 | 0.867 | 4.40 | 0.833 | 125.2 | 880.4 |
| sam2.1_t | taco | 0.817 | 0.896 | 2.50 | 0.904 | 130.1 | 897.1 |
| sam2.1_t | game | 0.902 | 0.944 | 1.19 | 0.945 | 161.7 | 949.2 |
| sam2.1_t.pt:plain | coco | 0.662 | 0.825 | 5.63 | 0.833 | 139.7 | 1116.4 |
| sam2.1_t.pt:plain | taco | 0.824 | 0.899 | 2.80 | 0.904 | 115.4 | 1115.0 |
| sam2.1_t.pt:plain | game | 0.895 | 0.936 | 1.26 | 0.945 | 87.9 | 916.5 |
| sam2.1_s | coco | 0.662 | 0.866 | 4.27 | 0.837 | 86.0 | 929.8 |
| sam2.1_s | taco | 0.838 | 0.916 | 2.62 | 0.905 | 80.9 | 889.3 |
| sam2.1_s | game | 0.910 | 0.950 | 1.14 | 0.942 | 74.1 | 906.5 |
| mobile_sam | coco | 0.645 | 0.847 | 5.44 | 0.803 | 83.5 | 450.4 |
| mobile_sam | taco | 0.778 | 0.909 | 2.81 | 0.900 | 84.2 | 441.7 |
| mobile_sam | game | 0.872 | 0.945 | 1.36 | 0.938 | 85.2 | 445.0 |

### Simulated effort: clicks to outline one object

Manual = fewest polygon vertices that outline the object with IoU ≥ 0.85 / 0.90 (Douglas–Peucker on the true outline: a perfect, tireless human). SAM = NoC from the table above. Each click of a human is also slower (precise placement on the edge) than a SAM click (anywhere inside).

| dataset | manual clicks @0.85 | SAM clicks @0.85 | clicks saved | manual @0.90 | SAM @0.90 |
|---|---|---|---|---|---|
| coco | 9.1 | 4.40 | +52% | 11.9 | 7.93 |
| taco | 7.9 | 2.50 | +68% | 12.2 | 3.37 |
| game | 4.0 | 1.19 | +70% | 4.2 | 1.51 |

## Auto-label (open-vocabulary detection)

The dataset's class names are the only text prompts (as in the app). Boxes, pycocotools; precision / recall at the app's default slider value 0.30 and IoU 0.5.

| model | dataset | images | objects | classes | mAP@0.5 | mAP@0.5:0.95 | precision@0.30 | recall@0.30 | ms / image |
|---|---|---|---|---|---|---|---|---|---|
| yolov8s-worldv2 | coco | 100 | 742 | 80 | 0.576 | 0.427 | 0.656 | 0.491 | 83.7 |
| yolov8s-worldv2 | taco | 100 | 447 | 28 | 0.046 | 0.038 | 0.286 | 0.022 | 83.1 |
| yolov8m-worldv2 | coco | 100 | 742 | 80 | 0.635 | 0.471 | 0.652 | 0.550 | 154.5 |
| yolov8m-worldv2 | taco | 100 | 447 | 28 | 0.060 | 0.053 | 0.412 | 0.031 | 153.0 |
| yoloe-11s-seg | coco | 100 | 742 | 80 | 0.531 | 0.380 | 0.654 | 0.447 | 106.7 |
| yoloe-11s-seg | taco | 100 | 447 | 28 | 0.084 | 0.074 | 0.118 | 0.013 | 103.5 |
| yolov8s-worldv2 | game | 88 | 190 | 4 | 0.069 | 0.047 | 0.000 | 0.000 | 71.7 |
| yolov8m-worldv2 | game | 88 | 190 | 4 | 0.035 | 0.032 | 0.000 | 0.000 | 124.3 |
| yoloe-11s-seg | game | 88 | 190 | 4 | 0.096 | 0.077 | 0.400 | 0.032 | 87.3 |
| yoloe-26s-seg | coco | 100 | 742 | 80 | 0.544 | 0.390 | 0.611 | 0.497 | 532.1 |
| yoloe-26s-seg | taco | 100 | 447 | 28 | 0.066 | 0.057 | 0.153 | 0.034 | 1177.4 |
| yoloe-26s-seg | game | 88 | 190 | 4 | 0.070 | 0.064 | 0.136 | 0.042 | 471.5 |
| yolov8s-worldv2.pt:half | coco | 50 | 367 | 80 | 0.648 | 0.498 | 0.627 | 0.450 | 224.9 |
| yolov8s-worldv2.pt:half | taco | 50 | 174 | 28 | 0.118 | 0.109 | 0.250 | 0.017 | 211.7 |
| yolov8s-worldv2.pt:half | game | 44 | 92 | 4 | 0.091 | 0.067 | 0.000 | 0.000 | 198.8 |
| yoloe-26s-seg.pt:examples | coco | 50 | 367 | 80 | 0.290 | 0.203 | 0.719 | 0.112 | 393.8 |
| yoloe-26s-seg.pt:examples | taco | 50 | 174 | 28 | 0.065 | 0.055 | 0.154 | 0.011 | 361.9 |
| yoloe-26s-seg.pt:examples | game | 44 | 92 | 4 | 0.680 | 0.570 | 0.900 | 0.489 | 336.3 |
| yolov8s-worldv2.pt:tiles | coco | 100 | 742 | 80 | 0.562 | 0.416 | 0.589 | 0.513 | 1058.6 |
| yolov8s-worldv2.pt:tiles | taco | 100 | 447 | 28 | 0.060 | 0.050 | 0.216 | 0.025 | 1147.6 |
| yolov8s-worldv2.pt:tiles | game | 88 | 190 | 4 | 0.061 | 0.043 | 0.000 | 0.000 | 1068.1 |
| yolov8s-worldv2.pt:syn | taco | 100 | 447 | 28 | 0.091 | 0.077 | 0.365 | 0.060 | 211.2 |
| yolov8s-worldv2.pt:syn | game | 88 | 190 | 4 | 0.337 | 0.268 | 0.750 | 0.047 | 197.6 |
| yolo11n.pt:project | coco | 50 | 367 | 80 | 0.667 | 0.486 | 0.739 | 0.447 | 121.9 |
| yolo11n.pt:project | taco | 50 | 174 | 28 | 0.022 | 0.018 | 0.033 | 0.023 | 126.7 |
| yolo11n.pt:project | game | 44 | 92 | 4 | 0.873 | 0.721 | 0.897 | 0.848 | 291.5 |

### Auto-label improvements: all images (mAP@0.5)

| variant | coco | taco | game |
|---|---|---|---|
| label names (app default) | 0.576 | 0.046 | 0.069 |
| + synonyms (eval/prompts/*.json) | – | 0.091 | 0.337 |
| + small-object tiles (~5x time) | 0.562 | 0.060 | 0.061 |

### Learning from the user's own boxes: test half (mAP@0.5)

Every second image is the test set; examples / training data come only from the other half.

| variant | coco | taco | game |
|---|---|---|---|
| label names (text) | 0.648 | 0.118 | 0.091 |
| visual examples, 5 per class (YOLOE-26s) | 0.290 | 0.065 | 0.680 |
| project model: YOLO11n trained on the other half | 0.667 | 0.022 | 0.873 |

COCO caveat: YOLO11n starts from COCO-trained weights, so its COCO number is not a fair test.

### Combined: project model + label names (test half, mAP@0.5)

switch>=N: a class uses the project model if it had at least N training boxes, otherwise its name; union>=N: classes below N get both detectors' boxes. In brackets: classes served by the project model. Same split and models as the table above; `eval/combined_eval.py`.

| rule | taco | game | coco |
|---|---|---|---|
| label names only | 0.118 (0/28) | 0.091 (0/4) | 0.648 (0/80) |
| project model only | 0.022 (28/28) | 0.873 (4/4) | 0.667 (80/80) |
| switch>=1 | 0.022 (23/28) | 0.873 (4/4) | 0.659 (56/80) |
| union>=1 | 0.022 (23/28) | 0.873 (4/4) | 0.679 (56/80) |
| switch>=3 | 0.101 (15/28) | 0.873 (4/4) | 0.656 (30/80) |
| union>=3 | 0.077 (15/28) | 0.873 (4/4) | 0.668 (30/80) |
| **switch>=5 (app)** | 0.099 (11/28) | 0.873 (4/4) | 0.653 (16/80) |
| union>=5 | 0.077 (11/28) | 0.873 (4/4) | 0.661 (16/80) |
| switch>=10 | 0.098 (9/28) | 0.873 (4/4) | 0.643 (6/80) |
| union>=10 | 0.077 (9/28) | 0.873 (4/4) | 0.651 (6/80) |
| switch>=20 | 0.106 (5/28) | 0.629 (3/4) | 0.647 (1/80) |
| union>=20 | 0.081 (5/28) | 0.873 (3/4) | 0.645 (1/80) |
| switch>=50 | 0.118 (1/28) | 0.091 (0/4) | 0.647 (1/80) |
| union>=50 | 0.088 (1/28) | 0.869 (0/4) | 0.645 (1/80) |

### Project model with copy-paste augmentation (test half, mAP@0.5)

Same split and training as above; during training objects are cut out (along their true outline, or as their box) and pasted mirrored into the same image (Ghiasi et al., CVPR 2021; Ultralytics `copy_paste`, fraction 0.5). "–": the dataset has no outlines. `eval/copypaste_eval.py`.

| variant | coco | taco | game |
|---|---|---|---|
| no copy-paste | 0.667 | 0.022 | 0.873 |
| copy-paste, outlines | 0.674 | 0.016 | – |
| **copy-paste, boxes as rectangles (app)** | 0.680 | 0.023 | 0.915 |

### Per class (yolov8s-worldv2): best and worst 5 per dataset (classes with ≥ 3 objects)

**coco**

| class | objects | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| bus | 3 | 1.000 | 0.816 |
| train | 5 | 1.000 | 0.817 |
| horse | 6 | 1.000 | 0.903 |
| microwave | 3 | 1.000 | 0.822 |
| refrigerator | 4 | 1.000 | 0.790 |
| … |  |  |  |
| sports ball | 9 | 0.228 | 0.188 |
| fork | 4 | 0.168 | 0.072 |
| apple | 9 | 0.127 | 0.096 |
| book | 44 | 0.087 | 0.062 |
| backpack | 7 | 0.060 | 0.035 |

**taco**

| class | objects | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| bottle | 34 | 0.233 | 0.184 |
| carton | 21 | 0.184 | 0.164 |
| plastic utensils | 3 | 0.084 | 0.067 |
| rope & strings | 3 | 0.084 | 0.017 |
| bottle cap | 26 | 0.059 | 0.033 |
| … |  |  |  |
| other plastic | 20 | 0.000 | 0.000 |
| plastic bag & wrapper | 60 | 0.000 | 0.000 |
| plastic container | 3 | 0.000 | 0.000 |
| straw | 14 | 0.000 | 0.000 |
| styrofoam piece | 8 | 0.000 | 0.000 |

**game**

| class | objects | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|
| flickering stripes | 52 | 0.168 | 0.127 |
| stretched polygon | 50 | 0.060 | 0.029 |
| corrupted pixels | 50 | 0.038 | 0.024 |
| missing texture | 38 | 0.011 | 0.009 |

## Smart tools (CLIP and the project model)

### Label suggestion: which label for a drawn box? (top-1 / top-3 accuracy, test half)

CLIP crop vs label names, plus K = 10 example boxes per label from the other half (Tip-Adapter style weight alpha). The app chooses the weight per project by leave-one-out on its own examples (`app/services/label_suggest.py`); chosen: coco: alpha 10, taco: alpha 0, game: examples only.

| variant | coco | taco | game |
|---|---|---|---|
| names only | 0.507 / 0.729 | 0.223 / 0.489 | 0.380 / 0.783 |
| names + examples, alpha 5 | 0.521 / 0.743 | 0.255 / 0.489 | 0.457 / 0.826 |
| names + examples, alpha 10 | 0.518 / 0.704 | 0.277 / 0.511 | 0.489 / 0.870 |
| names + examples, alpha 20 | 0.461 / 0.662 | 0.255 / 0.500 | 0.511 / 0.902 |
| names + examples, alpha 40 | 0.363 / 0.585 | 0.234 / 0.489 | 0.598 / 0.902 |
| names + examples, alpha 80 | 0.257 / 0.511 | 0.213 / 0.447 | 0.696 / 0.957 |
| examples only | 0.141 / 0.271 | 0.085 / 0.351 | 0.783 / 0.989 |
| auto per project | 0.518 / 0.704 | 0.223 / 0.489 | 0.783 / 0.989 |

### Text search (query = "a photo of <class>.")

| dataset | queries | precision@10 | mean AP | random order (share of images) |
|---|---|---|---|---|
| coco | 40 | 0.250 | 0.483 | 0.059 |
| taco | 17 | 0.271 | 0.322 | 0.125 |
| game | 4 | 0.525 | 0.559 | 0.455 |

### Near-duplicates: edited copies found / false pairs among different images

Copy = resized to 50 %, JPEG quality 40, 5 % crop, 15 % brighter (a hard case). App default 0.92.

| CLIP similarity ≥ | coco | taco | game |
|---|---|---|---|
| 0.85 | 95.0 % / 4 | 91.7 % / 27 | 91.7 % / 84 |
| 0.88 | 76.7 % / 0 | 60.0 % / 5 | 66.7 % / 29 |
| 0.9 | 51.7 % / 0 | 38.3 % / 1 | 38.3 % / 18 |
| 0.92 | 25.0 % / 0 | 20.0 % / 0 | 18.3 % / 6 |
| 0.94 | 5.0 % / 0 | 3.3 % / 0 | 3.3 % / 3 |
| 0.96 | 0.0 % / 0 | 0.0 % / 0 | 0.0 % / 0 |

### Label this one next vs random order (project model mAP@0.5 on the test half)

Mean over starting seeds; both orders start from the same 8 random images; the model is retrained every 8 images (`eval/active_eval.py`).

Smart only = pure diversity + uncertainty ranking; app = smart, then every second pick random from 24 finished images on (`next_image.MIX_AFTER`).

| dataset | images labelled | random order | smart only | app (smart, then mixed) |
|---|---|---|---|---|
| game | 8 | 0.584 | 0.584 | 0.584 |
| game | 16 | 0.637 | 0.745 | 0.745 |
| game | 24 | 0.769 | 0.775 | 0.775 |
| game | 32 | 0.889 | 0.801 | 0.830 |
| coco | 8 | 0.632 | 0.632 | 0.632 |
| coco | 16 | 0.628 | 0.678 | – |
| coco | 24 | 0.671 | 0.669 | – |
| coco | 32 | 0.674 | 0.679 | – |

![active learning](active_learning.png)

### Mistake finder on deliberately broken labels (10 % of objects)

Model trained on the broken training half. In-sample = images it was trained on; out-of-sample = the broken test half. Budget = review as many issues as there are mistakes (`eval/label_check_eval.py`).

| dataset | images | min score | mistakes | issues | recall | precision | missed | wrong label | loose box | recall @ budget |
|---|---|---|---|---|---|---|---|---|---|---|
| coco | in-sample | 0.3 | 38 | 108 | 0.50 | 0.18 | 0.46 | 0.39 | 0.67 | 0.34 |
| coco | in-sample | 0.5 | 38 | 54 | 0.37 | 0.26 | 0.39 | 0.39 | 0.33 | 0.34 |
| coco | in-sample | 0.7 | 38 | 19 | 0.18 | 0.37 | 0.15 | 0.23 | 0.17 | 0.34 |
| coco | out-of-sample | 0.3 | 37 | 89 | 0.32 | 0.14 | 0.39 | 0.25 | 0.33 | 0.19 |
| coco | out-of-sample | 0.5 | 37 | 49 | 0.27 | 0.20 | 0.31 | 0.25 | 0.25 | 0.19 |
| coco | out-of-sample | 0.7 | 37 | 16 | 0.11 | 0.25 | 0.08 | 0.17 | 0.08 | 0.19 |
| taco | in-sample | 0.3 | 27 | 61 | 0.04 | 0.02 | 0.00 | 0.11 | 0.00 | 0.04 |
| taco | in-sample | 0.5 | 27 | 22 | 0.04 | 0.04 | 0.00 | 0.11 | 0.00 | 0.04 |
| taco | in-sample | 0.7 | 27 | 6 | 0.04 | 0.17 | 0.00 | 0.11 | 0.00 | 0.04 |
| taco | out-of-sample | 0.3 | 17 | 41 | 0.06 | 0.02 | 0.17 | 0.00 | 0.00 | 0.00 |
| taco | out-of-sample | 0.5 | 17 | 16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| taco | out-of-sample | 0.7 | 17 | 6 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| game | in-sample | 0.3 | 10 | 9 | 0.50 | 0.56 | 0.50 | 0.33 | 0.67 | 0.50 |
| game | in-sample | 0.5 | 10 | 7 | 0.40 | 0.57 | 0.25 | 0.33 | 0.67 | 0.50 |
| game | in-sample | 0.7 | 10 | 5 | 0.30 | 0.60 | 0.25 | 0.33 | 0.33 | 0.50 |
| game | out-of-sample | 0.3 | 9 | 20 | 1.00 | 0.45 | 1.00 | 1.00 | 1.00 | 0.89 |
| game | out-of-sample | 0.5 | 9 | 13 | 0.89 | 0.61 | 1.00 | 1.00 | 0.67 | 0.89 |
| game | out-of-sample | 0.7 | 9 | 9 | 0.89 | 0.89 | 1.00 | 1.00 | 0.67 | 0.89 |

## Effort saved (user test)

_Not run yet: run the user test (`eval/USER_STUDY.md`), then_
`docker compose run --rm backend python -m eval.effort_analysis --project <id> --project <id>`.

## Failure cases

Generated automatically. SAM: worst IoU after 3 clicks (green = truth, red = result, dots = clicks). Detector: images with the most missed objects at 0.30 (green = truth, red = detections).

- [det_coco_1_yolo11n.pt-project.png](failures/det_coco_1_yolo11n.pt-project.png)
- [det_coco_1_yoloe-26s-seg.png](failures/det_coco_1_yoloe-26s-seg.png)
- [det_coco_1_yolov8s-worldv2.png](failures/det_coco_1_yolov8s-worldv2.png)
- [det_coco_1_yolov8s-worldv2.pt-half.png](failures/det_coco_1_yolov8s-worldv2.pt-half.png)
- [det_coco_2_yolo11n.pt-project.png](failures/det_coco_2_yolo11n.pt-project.png)
- [det_coco_2_yoloe-26s-seg.png](failures/det_coco_2_yoloe-26s-seg.png)
- [det_coco_2_yolov8s-worldv2.png](failures/det_coco_2_yolov8s-worldv2.png)
- [det_coco_2_yolov8s-worldv2.pt-half.png](failures/det_coco_2_yolov8s-worldv2.pt-half.png)
- [det_coco_3_yolo11n.pt-project.png](failures/det_coco_3_yolo11n.pt-project.png)
- [det_coco_3_yoloe-26s-seg.png](failures/det_coco_3_yoloe-26s-seg.png)
- [det_coco_3_yolov8s-worldv2.png](failures/det_coco_3_yolov8s-worldv2.png)
- [det_coco_3_yolov8s-worldv2.pt-half.png](failures/det_coco_3_yolov8s-worldv2.pt-half.png)
- [det_coco_4_yolo11n.pt-project.png](failures/det_coco_4_yolo11n.pt-project.png)
- [det_coco_4_yoloe-26s-seg.png](failures/det_coco_4_yoloe-26s-seg.png)
- [det_coco_4_yolov8s-worldv2.png](failures/det_coco_4_yolov8s-worldv2.png)
- [det_coco_4_yolov8s-worldv2.pt-half.png](failures/det_coco_4_yolov8s-worldv2.pt-half.png)
- [det_game_1_yolo11n.pt-project.png](failures/det_game_1_yolo11n.pt-project.png)
- [det_game_1_yoloe-26s-seg.png](failures/det_game_1_yoloe-26s-seg.png)
- [det_game_1_yoloe-26s-seg.pt-examples.png](failures/det_game_1_yoloe-26s-seg.pt-examples.png)
- [det_game_1_yolov8s-worldv2.png](failures/det_game_1_yolov8s-worldv2.png)
- [det_game_1_yolov8s-worldv2.pt-half.png](failures/det_game_1_yolov8s-worldv2.pt-half.png)
- [det_game_1_yolov8s-worldv2.pt-syn.png](failures/det_game_1_yolov8s-worldv2.pt-syn.png)
- [det_game_2_yolo11n.pt-project.png](failures/det_game_2_yolo11n.pt-project.png)
- [det_game_2_yoloe-26s-seg.png](failures/det_game_2_yoloe-26s-seg.png)
- [det_game_2_yoloe-26s-seg.pt-examples.png](failures/det_game_2_yoloe-26s-seg.pt-examples.png)
- [det_game_2_yolov8s-worldv2.png](failures/det_game_2_yolov8s-worldv2.png)
- [det_game_2_yolov8s-worldv2.pt-half.png](failures/det_game_2_yolov8s-worldv2.pt-half.png)
- [det_game_2_yolov8s-worldv2.pt-syn.png](failures/det_game_2_yolov8s-worldv2.pt-syn.png)
- [det_game_3_yolo11n.pt-project.png](failures/det_game_3_yolo11n.pt-project.png)
- [det_game_3_yoloe-26s-seg.png](failures/det_game_3_yoloe-26s-seg.png)
- [det_game_3_yoloe-26s-seg.pt-examples.png](failures/det_game_3_yoloe-26s-seg.pt-examples.png)
- [det_game_3_yolov8s-worldv2.png](failures/det_game_3_yolov8s-worldv2.png)
- [det_game_3_yolov8s-worldv2.pt-half.png](failures/det_game_3_yolov8s-worldv2.pt-half.png)
- [det_game_3_yolov8s-worldv2.pt-syn.png](failures/det_game_3_yolov8s-worldv2.pt-syn.png)
- [det_game_4_yolo11n.pt-project.png](failures/det_game_4_yolo11n.pt-project.png)
- [det_game_4_yoloe-26s-seg.png](failures/det_game_4_yoloe-26s-seg.png)
- [det_game_4_yoloe-26s-seg.pt-examples.png](failures/det_game_4_yoloe-26s-seg.pt-examples.png)
- [det_game_4_yolov8s-worldv2.png](failures/det_game_4_yolov8s-worldv2.png)
- [det_game_4_yolov8s-worldv2.pt-half.png](failures/det_game_4_yolov8s-worldv2.pt-half.png)
- [det_game_4_yolov8s-worldv2.pt-syn.png](failures/det_game_4_yolov8s-worldv2.pt-syn.png)
- [det_taco_1_yolo11n.pt-project.png](failures/det_taco_1_yolo11n.pt-project.png)
- [det_taco_1_yoloe-26s-seg.png](failures/det_taco_1_yoloe-26s-seg.png)
- [det_taco_1_yolov8s-worldv2.png](failures/det_taco_1_yolov8s-worldv2.png)
- [det_taco_1_yolov8s-worldv2.pt-half.png](failures/det_taco_1_yolov8s-worldv2.pt-half.png)
- [det_taco_1_yolov8s-worldv2.pt-syn.png](failures/det_taco_1_yolov8s-worldv2.pt-syn.png)
- [det_taco_2_yolo11n.pt-project.png](failures/det_taco_2_yolo11n.pt-project.png)
- [det_taco_2_yoloe-26s-seg.png](failures/det_taco_2_yoloe-26s-seg.png)
- [det_taco_2_yolov8s-worldv2.png](failures/det_taco_2_yolov8s-worldv2.png)
- [det_taco_2_yolov8s-worldv2.pt-half.png](failures/det_taco_2_yolov8s-worldv2.pt-half.png)
- [det_taco_2_yolov8s-worldv2.pt-syn.png](failures/det_taco_2_yolov8s-worldv2.pt-syn.png)
- [det_taco_3_yolo11n.pt-project.png](failures/det_taco_3_yolo11n.pt-project.png)
- [det_taco_3_yoloe-26s-seg.png](failures/det_taco_3_yoloe-26s-seg.png)
- [det_taco_3_yolov8s-worldv2.png](failures/det_taco_3_yolov8s-worldv2.png)
- [det_taco_3_yolov8s-worldv2.pt-half.png](failures/det_taco_3_yolov8s-worldv2.pt-half.png)
- [det_taco_3_yolov8s-worldv2.pt-syn.png](failures/det_taco_3_yolov8s-worldv2.pt-syn.png)
- [det_taco_4_yolo11n.pt-project.png](failures/det_taco_4_yolo11n.pt-project.png)
- [det_taco_4_yoloe-26s-seg.png](failures/det_taco_4_yoloe-26s-seg.png)
- [det_taco_4_yolov8s-worldv2.png](failures/det_taco_4_yolov8s-worldv2.png)
- [det_taco_4_yolov8s-worldv2.pt-half.png](failures/det_taco_4_yolov8s-worldv2.pt-half.png)
- [det_taco_4_yolov8s-worldv2.pt-syn.png](failures/det_taco_4_yolov8s-worldv2.pt-syn.png)
- [sam_coco_1_sam2.1_t.png](failures/sam_coco_1_sam2.1_t.png)
- [sam_coco_2_sam2.1_t.png](failures/sam_coco_2_sam2.1_t.png)
- [sam_coco_3_sam2.1_t.png](failures/sam_coco_3_sam2.1_t.png)
- [sam_coco_4_sam2.1_t.png](failures/sam_coco_4_sam2.1_t.png)
- [sam_coco_5_sam2.1_t.png](failures/sam_coco_5_sam2.1_t.png)
- [sam_coco_6_sam2.1_t.png](failures/sam_coco_6_sam2.1_t.png)
- [sam_game_1_sam2.1_t.png](failures/sam_game_1_sam2.1_t.png)
- [sam_game_2_sam2.1_t.png](failures/sam_game_2_sam2.1_t.png)
- [sam_game_3_sam2.1_t.png](failures/sam_game_3_sam2.1_t.png)
- [sam_game_4_sam2.1_t.png](failures/sam_game_4_sam2.1_t.png)
- [sam_game_5_sam2.1_t.png](failures/sam_game_5_sam2.1_t.png)
- [sam_game_6_sam2.1_t.png](failures/sam_game_6_sam2.1_t.png)
- [sam_taco_1_sam2.1_t.png](failures/sam_taco_1_sam2.1_t.png)
- [sam_taco_2_sam2.1_t.png](failures/sam_taco_2_sam2.1_t.png)
- [sam_taco_3_sam2.1_t.png](failures/sam_taco_3_sam2.1_t.png)
- [sam_taco_4_sam2.1_t.png](failures/sam_taco_4_sam2.1_t.png)
- [sam_taco_5_sam2.1_t.png](failures/sam_taco_5_sam2.1_t.png)
- [sam_taco_6_sam2.1_t.png](failures/sam_taco_6_sam2.1_t.png)
