# Model card: `oil_leak_seg_v1`

| | |
|---|---|
| Architecture | YOLO26s-seg (Ultralytics 8.4.226), 10.4 M parameters (fused), 34.3 GFLOPs |
| Input | RGB, 640 x 640 |
| Classes | `0 oil_leak`, `1 pipe_leak`, `2 water` |
| Training | Baseline: COCO checkpoint, 100 epochs, seed 0. Released model: baseline fine-tuned 30 epochs on the cleaned data (AdamW, lr0 5e-4, warm-up 1 epoch, seed 0). |
| Hardware | Kaggle, 1 x Tesla T4 |
| Notebook | `training/notebooks/oil_leak_training.ipynb` |

## Data

Eight public datasets from Roboflow Universe, merged and re-mapped to the three classes:

| Workspace / project | Used as |
|---|---|
| `tryout/oil-leak` | oil_leak |
| `gui-9ur92/oil-leaks-detection` | oil_leak |
| `oil-detection/oil-leak-detection` | oil_leak |
| `ucf-hbgtt/se-spill-data` | oil_leak + water (reviewed, see below) |
| `oil-spill-a0l20/oil-stain-detection` | oil_leak |
| `pipe-leak/pipe-leak-yshqq` | pipe_leak |
| `computervision-naujm/puddle-segmentation-zwiab` | water |
| `projet-industrie/water-puddles-du0za` | water |

* Box-only labels were converted to masks with SAM 2.1 (box prompt); if SAM covered < 10 % of the box, the box was kept.
* Split 80 / 10 / 10 **by original photo** (Roboflow `.rf.` stem, md5 hash), so augmented copies never cross splits.
* Final size: **5,766 train / 955 val / 381 test** images.
* Check each dataset's licence on Roboflow Universe before redistributing the data.

### Label review of the `ucf` subset

The `ucf` subset is the most refinery-like source and caused most errors. All 129 original photos were reviewed
(`training/data_review/decisions.csv`): **54 kept, 75 removed**, by reason: unsure oil vs water 25, polygon much
larger than the liquid 18, polygon on a non-liquid surface 17, wet surface without a puddle 9, tiny / far 3,
the same scene labelled both oil and water 3.

## Results (test set, 381 images, after the review)

Mask mAP, conf / IoU defaults of `model.val()`; image level at conf 0.35.

| Model | mAP50 all | mAP50-95 all | oil_leak | pipe_leak | water |
|---|---|---|---|---|---|
| Baseline (100 ep) | 0.771 | 0.476 | 0.731 | 0.907 | 0.673 |
| **Released (baseline + 30 ep fine-tune)** | **0.778** | **0.480** | **0.755** | 0.899 | **0.680** |

| Image level (released) | Found | False alarms |
|---|---|---|
| oil_leak | 45 / 51 | 0 |
| pipe_leak | 102 / 104 | 0 |
| water | 181 / 188 | 1 |

Validation set (955 images): mAP50 all 0.761, oil 0.693, pipe 0.858, water 0.733.

**Effect of the label review on the measurement itself:** the *same* baseline model scores oil mAP50 0.667 on the
test set before the review and 0.731 after it. Noisy test labels hid about 6 points of real performance.

### Test-time image size (baseline model)

| imgsz | oil mAP50 | all mAP50 | ms / image (T4) |
|---|---|---|---|
| **640** | **0.667** | **0.747** | **15.9** |
| 800 | 0.628 | 0.727 | 24.4 |
| 960 | 0.588 | 0.695 | 33.3 |
| 1280 | 0.403 | 0.573 | 63.3 |

(Measured before the review; the ranking is what matters: train and run at 640.)

## Limitations

* Trained on public internet images, **not yet on footage from the MC200 camera** at the site. Expect a drop on
  site until site images are added.
* The test set has only 51 images that contain oil: a difference of 2 images is about 4 points of image-level
  recall. The fine-tune gain (+0.024 oil mAP50) is within that noise and also includes 30 extra epochs, so it
  is not attributable to the label review alone. Single seed.
* Oil vs water on a single RGB frame is genuinely ambiguous (dark wet concrete, reflections). The tracker
  (persistence + growth) is part of the system for this reason.
* Not evaluated at night, in rain, or with IR mode.
* **People are a known false positive of v1.** In the first live webcam test, hair, skin and a red jacket were
  segmented as `oil_leak` and the tracker confirmed it (the face stayed in view and grew as it moved closer).
  The training data has no people. Mitigations: the runtime person filter (`person_filter` in the config) and
  the v2 fine-tune with ~800 background images (section 7 of the notebook).

## Intended use

Decision support for operators: it raises `warning` / `critical` alerts for a human to check. It is not a
certified safety system and must not replace gas detectors, pressure monitoring or inspections.
