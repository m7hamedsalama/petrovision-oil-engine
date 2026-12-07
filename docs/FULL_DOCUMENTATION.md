# PetroVision 360 Oil Leak Engine

## Master Engineering Documentation

**Document scope:** this document describes the files and behavior present in `petrovision-oil-engine/`, including the training notebook, runtime code, configuration profiles, tests, documentation, and checked-in output samples. It is an engineering reference, not a safety certification.

**Source-of-truth note:** several older documents still describe v1 names or tracker thresholds that do not match the current `configs/default.yaml`. Where they disagree, this document distinguishes the artifact that reports the value and identifies the deployed default explicitly. Do not copy historical model-card or alert-documentation thresholds into a production configuration without validating them against the desired policy.

## 1. Executive Summary and Problem Statement

### 1.1 Mission

The PetroVision Oil Engine is the petroleum and hydraulic leak-segmentation service within the PetroVision-360 computer-vision system. It analyzes ordinary RGB imagery from live cameras and uploaded media, identifies leak-like regions, tracks them over time, and publishes operator-facing warning and critical events.

Its decision-support scope is deliberately narrower than a safety-instrumented system:

- It detects image evidence and provides mask outlines, confidence, location, temporal measurements, and snapshots.
- It does not measure pressure, flow, chemical composition, or the presence of hazardous gas.
- It is not a certified safety instrument and must not replace inspections, gas detectors, pressure monitoring, or other site safety controls.
- Operators must review alerts and site-specific validation results before relying on the system.

### 1.2 Target classes and intended interpretation

The model uses a fixed class ordering:

| Class ID | Model class | Intended visual content | Can create an alert? |
|---:|---|---|---|
| 0 | `oil_leak` | Petroleum, fuel, lubricant, hydraulic fluid, oil spills, and oil-like stains | Yes |
| 1 | `pipe_leak` | Pipe leaks, drips, or localized fluid escaping from pipework | Yes |
| 2 | `water` | Water puddles and other non-hazardous water accumulation, used to teach fluid distinction and suppress oil false alarms | No |

Class order is important: the model checkpoint, configuration, and training labels are expected to agree on `oil_leak`, `pipe_leak`, `water`. On load, the runtime compares the configured class list with the model's `names` and uses the model's names if they differ, logging a warning.

### 1.3 Industrial vision challenges

The target domain contains several classes of ambiguity:

1. **Water, oil, and reflective surfaces:** wet concrete, dark puddles, polished flooring, reflections, and shadows can look similar in a single RGB frame. The explicit `water` class is intended to teach a counterexample class, but it does not make every oil-versus-water scene unambiguous.
2. **People and PPE:** hair, skin, dark clothing, gloves, red jackets, and worker movement were identified as false-positive sources in early live tests. The training workflow adds person/general-scene negatives; the runtime additionally applies a dedicated person detector and suppression filter.
3. **Temporal flicker:** moving shadows, reflections, camera noise, and drying water can be present in only a few frames. The tracker asks whether a candidate persists and, where required, grows before it becomes a critical leak event.
4. **Old stains:** persistent historical stains should not repeatedly trigger a new-leak alarm. Known baseline boxes and a stable-area timer let a track be classified as an old stain and ignored unless its detected area grows.
5. **Changing viewpoint and scale:** a mask changes shape as the camera moves, a camera reconnects, or a leak expands. Track matching uses both box IoU and a center-inside fallback; area is smoothed with a short median history.
6. **Site domain shift:** the training set is based on public images. The model card explicitly says the checkpoint had not yet been validated on the deployment site's MC200 footage and had not been evaluated at night, in rain, or in IR mode.

### 1.4 Capability summary

- YOLO26s instance segmentation for `oil_leak`, `pipe_leak`, and `water`.
- SAM 2.1 box-prompt mask generation in the training workflow.
- UCF refinery-like label audit and dataset cleaning.
- COCO 2017 hard-negative fine-tuning for people and general scenes.
- v3 class rebalancing and v4 oil-domain expansion.
- Runtime water-overlap, glare, overexposure, person, ROI, minimum-area, and temporal filters.
- Stateful multi-track detection with candidate, suspected, confirmed leak, and old-stain states.
- FastAPI REST endpoints, MJPEG preview, WebSocket alert streaming, optional webhook and MQTT integrations.
- JSONL event persistence, alert snapshots, image annotations, and processed video outputs.
- GPU-free test design using fake model implementations.

## 2. Model Evolution and Training Engineering: v1 to v4

### 2.1 Notebook and naming

The reproducible training work is in `training/notebooks/petrovision-oil-engine.ipynb`. It is organized into 14 numbered notebook sections and executed as a Kaggle/Tesla T4 workflow using Roboflow, Ultralytics, YOLO26s-seg, and SAM.

The notebook's checkpoint names are:

| Notebook stage | Run/checkpoint name | Role |
|---|---|---|
| Baseline | `baseline_s` | Initial YOLO26s-seg benchmark before manual UCF cleanup |
| Clean set | `clean_s`, `best_clean_s.pt` | Audited-UCF model described in notebook as v1 |
| Hard negatives | `neg_s`, `neg_s_v2` | v2 fine-tune adding COCO people and general backgrounds |
| Rebalanced | `v3_s`, `best_v3_s.pt` | v3 with oil oversampling, majority caps, and cosine fine-tuning |
| Domain expansion | `v4_s`, `best_v4_s.pt` | v4 checkpoint and notebook's production model |

The checked-out runtime filename is `app/models/weights/oil_leak_seg_v4.pt`; `configs/default.yaml` points to it. The model binary's presence does not itself prove that it is byte-for-byte identical to the notebook's `best_v4_s.pt`, because the notebook does not record a checksum or an explicit rename/release manifest in the inspected source.

### 2.2 Dataset sources and class mapping

The initial merged dataset uses eight Roboflow Universe projects:

| Workspace/project | Source labels mapped to | Target class ID |
|---|---|---:|
| `tryout/oil-leak` | `oil` | 0 (`oil_leak`) |
| `gui-9ur92/oil-leaks-detection` | `oil-leak` | 0 (`oil_leak`) |
| `oil-detection/oil-leak-detection` | `OilLeak` | 0 (`oil_leak`) |
| `ucf-hbgtt/se-spill-data` | `spill-leak-stain` -> oil; `outdoor-water` -> water | 0 or 2 |
| `oil-spill-a0l20/oil-stain-detection` | all source classes | 0 (`oil_leak`) |
| `pipe-leak/pipe-leak-yshqq` | `leak` | 1 (`pipe_leak`) |
| `computervision-naujm/puddle-segmentation-zwiab` | `puddle` | 2 (`water`) |
| `projet-industrie/water-puddles-du0za` | `flaque` | 2 (`water`) |

The notebook queries the available versions of each project and downloads the latest version in YOLO format. Roboflow authentication is read from the Kaggle secret `ROBOFLOW_API_KEY`, not from a key embedded in the notebook.

**Licensing:** these sources are public datasets, not automatically public-domain assets. Review each dataset's Roboflow licence and distribution terms before redistributing source images, generated masks, or derived datasets.

### 2.3 Deduplication, grouping, and data splits

The notebook applies two safeguards against leakage across train/validation/test:

1. **Exact-image deduplication:** it computes an MD5 hash of each image file and skips a hash already seen in the merged set. This removes identical images downloaded from multiple sources.
2. **Original-photo group assignment:** for datasets that need re-splitting, the group stem is the image basename before `.rf.`. A deterministic group hash is computed from `dataset_name/stem` using MD5, modulo 100:
   - values 0-79 -> `train`;
   - values 80-89 -> `val`;
   - values 90-99 -> `test`.

This keeps a Roboflow augmented family sharing the same `.rf.` stem in one split. For source projects that already contain `train`, `valid`, and/or `test` directories, those source splits are mapped to `train`, `val`, and `test`, respectively, rather than automatically rehashed. The notebook only performs its deterministic group split when it sees a train-only source.

The original baseline cleanup stage reports 5,877 train, 965 validation, and 390 test images after its initial heuristic filtering. The model card's later cleaned benchmark reports 5,766 train, 955 validation, and 381 test images. These are counts from different curation/training stages and should not be treated as one immutable dataset size.

### 2.4 SAM 2.1 box-to-mask conversion

The data-unification cell instantiates Ultralytics SAM with `sam2.1_b.pt` and uses source detection boxes to prompt masks. Existing polygon/mask labels are retained after class remapping. Detection-only labels are converted as follows:

1. Convert normalized YOLO center/width/height boxes to pixel `xyxy` prompts.
2. Call SAM on the source image with those boxes.
3. Threshold each predicted mask at 0.5 and find external contours.
4. Compute contour areas. Ignore a contour when it is below either:
   - `MIN_PART = 0.20` times the largest contour area for that prompt; or
   - 20 pixels.
5. Simplify remaining contours with `approxPolyDP` epsilon equal to `0.002 * contour_perimeter`, normalize points into `[0, 1]`, and write YOLO segmentation polygon rows.
6. Compute mask coverage relative to the original box. If there are no usable contours, or total retained mask coverage is less than `MIN_COVER = 0.10`, use the original box rectangle as a polygon fallback.

The fallback avoids dropping the original detection entirely when SAM returns an empty or very small mask. It also means not every generated label has the same boundary quality: fallback boxes are coarser than successfully generated SAM polygons.

### 2.5 Baseline and UCF audit

The UCF refinery-like subset was identified as a major source of errors. The notebook first applies a heuristic that removes image polygons covering more than 25% of the image (`MAX_FRAC = 0.25`), retaining 226 of 278 images in that initial baseline experiment.

The manual review in `training/data_review/decisions.csv` covers 129 original UCF photos. A decision is attached to the original stem and applies to its augmented copies. Counts from the decision CSV:

| Decision code | Count | Interpretation |
|---|---:|---|
| `keep` | 54 | Labels reasonably tight and visually credible |
| `unsure` | 25 | Oil/water/stain identity unclear, often due to dark or distant regions |
| `coarse` | 18 | Polygons materially larger than the liquid or spanning equipment/floor |
| `wrong` | 17 | Polygon on non-liquid surfaces such as pipes, insulation, walls, or valves |
| `wet` | 9 | Wet surface or droplets without a puddle; excluded under the review protocol |
| `tiny_far` | 3 | Too small or distant to be useful at the target camera scale |
| `conflict` | 3 | Near-identical images labelled with inconsistent classes |
| **Total** | **129** | 54 kept and 75 removed |

The decision scripts render nine-image grids, label each polygon by class, build the cleaned dataset from only `keep` decisions, export a CSV, and render a stratified second-person spot-check sample. The cleaner copies labels only when present and preserves the split from the UCF review index. Its implementation deletes an existing output directory before rebuilding it; run it only against a disposable, intended output path.

### 2.6 Iteration chronicle

#### Baseline and v1 / clean training

- Model family: `yolo26s-seg`.
- Baseline: COCO initialization, 100 epochs, 640 image size, batch 16, patience 20, device 0, four workers, seed 0, deterministic training enabled.
- Notebook baseline validation reports box mAP50 0.749 and mask mAP50 0.745. Notebook class mask mAP50 values were oil 0.654, pipe 0.850, and water 0.731.
- Source-ablation analysis found that raw UCF images were associated with oil false positives. The notebook reports a raw-UCF comparison in which oil mask mAP50 changed from 0.667 to 0.735 after excluding raw UCF, while `ucf_only` scored 0.240. The model card separately reports the pre-review baseline oil score as 0.667 and post-review baseline oil score as 0.731.
- Notebook section 07 replaces raw UCF images with the manually audited UCF subset while keeping the source split. Section 08 calls for retraining under the same baseline hyperparameters and seed to make `clean_s` / `best_clean_s.pt`, named v1 in the notebook.

There is a material documentation discrepancy for v1: the notebook describes a clean-data retrain for 100 epochs, while `docs/MODEL_CARD.md` calls the released model a baseline plus a 30-epoch fine-tune on cleaned data. The model card specifies AdamW, initial learning rate `5e-4`, one warm-up epoch, and seed 0 for that 30-epoch fine-tune. Both statements are preserved here as their respective source descriptions; the checked-in documentation does not establish that they refer to exactly the same run.

#### v2: hard-negative mining

- Objective: reduce false positives on workers/people and non-industrial backgrounds.
- Negative pool: 800 COCO 2017 `val2017` background images, selected as 600 images containing people and 200 general scenes.
- Negative examples have empty YOLO label files and are split 80/10/10.
- Start from the cleaned v1 checkpoint.
- Training recipe: 20 epochs; `imgsz=640`; batch 16; `AdamW`; `lr0=0.0005`; warm-up 1 epoch; patience 8; seed 0; `deterministic=True`.
- Evaluation in the notebook includes the held-out leak test and separate person/general-scene negative groups. In the stored comparison, v2 has mask mAP50 0.729 overall, and false alarms of 2/60 on people and 0/20 on general scenes at confidence 0.35; at confidence 0.50 it has 1/60 and 0/20, respectively.

The notebook mentions optional local/webcam images as a possible source of site-specific negatives in the broader workflow discussion, but the inspected training cells implement COCO negatives. No local webcam-negative collection is recorded as part of the notebook's executed v2 dataset. If adding webcam frames, treat them as explicit negative examples only when they have been reviewed and contain no target-class leak; the intended representation is an image with an empty label file.

#### v3: class rebalancing and cosine fine-tuning

- Motivation: water and pipe examples outnumbered oil examples by more than 4:1.
- Oil training images are repeated three times (`OIL_REPEAT=3`).
- Training caps include up to 1,600 pipe images, 1,100 water images, 150 Roboflow background images, 350 COCO person images, and 100 COCO general-scene images.
- The same COCO validation/test images as v2 are retained for comparisons.
- Training recipe: 30 epochs; `imgsz=640`; batch 16; `AdamW`; `lr0=0.0006`; cosine LR enabled; two warm-up epochs; `copy_paste=0.1`; patience 10; seed 0; deterministic training.
- Notebook held-out results: overall mask mAP50 0.790, oil 0.804 (precision 0.869, recall 0.773), pipe 0.888 (precision 0.880, recall 0.851), water 0.677 (precision 0.741, recall 0.573).
- Hard-negative image false alarms are 0/60 person and 0/20 other at both confidence 0.35 and 0.50.
- The Ultralytics summary reports overall mask mAP50-95 0.485 for this test run.

#### v4: multi-domain expansion and production checkpoint

- Objective: improve coverage across industrial surfaces, lighting, and fluid types such as fuel, hydraulic fluid, motor oil, and other spills.
- Three added Roboflow sources:
  - `oil-spillage/oil_spill-vddnj`, include label names containing `spill` or `oil`;
  - `trash-qswmi/spill-detection-v2-rbi74`, include names containing `oil`, `fuel`, `hydraulic`, `lubricant`, `grease`, `diesel`, or `petrol`;
  - `chiranjeevi-p2jmx/oil-leak-detection-axcq4`, include names containing `oil` or `leak`.
- V4 source labels are filtered to exclude names containing `water`, `no_oil`, `no-oil`, `no oil`, `clean`, `normal`, `background`, `puddle`, or `person`. Each added dataset is capped at 1,200 unique images after deduplication.
- The notebook also reuses the pipe and base oil/water data, caps pipe training at 1,600, water at 750, Roboflow background at 100, and COCO at 350 person plus 100 general-scene training images. The COCO evaluation pool uses up to 600 person and 200 other images.
- The added oil data is shuffled, with 10% assigned to validation and the rest to training; the notebook's additional oil-source logic does not describe a separate new test set.
- Training recipe: 50 epochs; `imgsz=640`; batch 16; `AdamW`; `lr0=0.001`; cosine LR enabled; three warm-up epochs; `copy_paste=0.20`; `mixup=0.08`; `erasing=0.3`; patience 15; seed 0; deterministic training.
- The output checkpoint is `best_v4_s.pt`; the current service configuration expects `oil_leak_seg_v4.pt`.
- Notebook held-out results: overall mask mAP50 0.744; oil 0.746 (P 0.782, R 0.660); pipe 0.876 (P 0.855, R 0.860); water 0.610 (P 0.707, R 0.499). Overall mask mAP50-95 is 0.442.
- Negative-scene false alarms are 1/60 person and 0/20 other at confidence 0.25 and 0.35, and 0/60 person and 0/20 other at confidence 0.50.

V4 was selected for its cross-domain emphasis and negative-scene behavior, not because its oil mAP50 exceeds the v3 result. Its notebook results show lower oil mAP50 than v3 but improved negative-scene false alarms at confidence 0.50. Deployment thresholds must be selected for site-specific miss/false-alarm tradeoffs.

### 2.7 Evaluation tables

#### Model-card benchmark: reviewed 381-image test set

The model card reports mask mAP using `model.val()` defaults, with image-level analysis at confidence 0.35. It reports per-class mAP50, but not per-class mAP50-95 values.

| Model-card run | Test images | Mask mAP50 all | Mask mAP50-95 all | Oil mask mAP50 | Pipe mask mAP50 | Water mask mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, after label review | 381 | 0.771 | 0.476 | 0.731 | 0.907 | 0.673 |
| Released model-card v1 (baseline + 30-epoch fine-tune) | 381 | 0.778 | 0.480 | 0.755 | 0.899 | 0.680 |

Per-class mask mAP50-95 is **not reported** in the model card's stored table. Do not infer it from the aggregate metric.

#### Notebook run comparison

The notebook's comparison JSON records per-class mask mAP50 and some precision/recall values; its printed Ultralytics table records aggregate mask mAP50-95. The retained per-class comparison artifacts do not provide a complete per-class mAP50-95 table.

| Notebook checkpoint/test run | Test images | Overall mask mAP50 | Overall mask mAP50-95 | Oil mask mAP50 | Pipe mask mAP50 | Water mask mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_s`, original raw test split | 390 | 0.747 | 0.464 | 0.667 | 0.907 | 0.667 |
| `neg_s` / v2 comparison | 392 | 0.729 | 0.455 | 0.661 | 0.863 | 0.664 |
| `clean_s` comparison recorded alongside v3 | 381 | 0.778 | 0.480 | 0.755 | 0.899 | 0.680 |
| `v3_s` / v3 | 381 | 0.790 | 0.485 | 0.804 | 0.888 | 0.677 |
| `v4_s` / v4 | 381 | 0.744 | 0.442 | 0.746 | 0.876 | 0.610 |

The `392`-image v2 run includes the notebook's specific test split and 38 background images; later clean/v3/v4 comparisons report 381 test images, also with 38 backgrounds in their Ultralytics scan. These test-set changes are another reason not to interpret the sequence as a perfectly controlled single-test-set ranking.

#### Notebook v3/v4 per-class precision and recall

| Checkpoint | Class | Mask mAP50 | Precision | Recall |
|---|---|---:|---:|---:|
| v3 | `oil_leak` | 0.804 | 0.869 | 0.773 |
| v3 | `pipe_leak` | 0.888 | 0.880 | 0.851 |
| v3 | `water` | 0.677 | 0.741 | 0.573 |
| v4 | `oil_leak` | 0.746 | 0.782 | 0.660 |
| v4 | `pipe_leak` | 0.876 | 0.855 | 0.860 |
| v4 | `water` | 0.610 | 0.707 | 0.499 |

Per-class mask mAP50-95 values for these notebook comparison runs were not stored in the displayed per-class JSON. The aggregate mAP50-95 is retained above from the Ultralytics summary.

#### Image-level recall and false alarms

Model-card image-level results for the released model-card v1 at confidence 0.35:

| Class | Images found | Image-level false alarms |
|---|---:|---:|
| `oil_leak` | 45 / 51 | 0 |
| `pipe_leak` | 102 / 104 | 0 |
| `water` | 181 / 188 | 1 |

The model card's validation set has 955 images and all-class mAP50 0.761; per-class validation mAP50 is oil 0.693, pipe 0.858, water 0.733.

Negative-image results from the notebook:

| Checkpoint | Confidence | Person false-alarm images | General-scene false-alarm images |
|---|---:|---:|---:|
| v2 | 0.35 | 2 / 60 | 0 / 20 |
| v2 | 0.50 | 1 / 60 | 0 / 20 |
| v3 | 0.35 | 0 / 60 | 0 / 20 |
| v3 | 0.50 | 0 / 60 | 0 / 20 |
| v4 | 0.25 | 1 / 60 | 0 / 20 |
| v4 | 0.35 | 1 / 60 | 0 / 20 |
| v4 | 0.50 | 0 / 60 | 0 / 20 |

These are image-level false-alarm counts over the notebook's particular selected negative groups, not a guarantee of zero production false alarms.

#### Baseline input-size sweep

The model card's baseline sweep was measured on a Tesla T4 before label review. Its conclusion is to train and run at 640 for this model.

| `imgsz` | Oil mask mAP50 | All mask mAP50 | Milliseconds/image |
|---:|---:|---:|---:|
| 640 | 0.667 | 0.747 | 15.9 |
| 800 | 0.628 | 0.727 | 24.4 |
| 960 | 0.588 | 0.695 | 33.3 |
| 1280 | 0.403 | 0.573 | 63.3 |

The table supports the ranking of tested sizes for that baseline/test protocol only; measure latency and quality on the actual target device.

### 2.8 Training reproducibility and caveats

- The notebook uses a Tesla T4, YOLO26s-seg, 640-pixel images, and seed 0 for its controlled training stages. It sets `deterministic=True`.
- The model card names Ultralytics 8.4.226; captured notebook outputs include Ultralytics 8.4.227 and Python 3.13.16. Pinning the exact training environment is necessary for strict reproduction.
- The notebook downloads current Roboflow project versions; dataset versions can change. Record versions and hashes for a reproducible future run.
- Public internet images are not equivalent to the target camera viewpoint. Site frames should be captured and reviewed by scene, not randomly split across adjacent frames.
- The reviewed oil test class contains only 51 oil images in the model-card protocol. The model card notes that a two-image difference is about four percentage points of image-level recall and that the observed +0.024 oil mAP50 fine-tune gain is within that uncertainty and also includes extra epochs.
- Only a single seed is documented. Night, rain, and IR were not evaluated.

## 3. End-to-End Inference and Post-Processing Architecture

### 3.1 Runtime component map

| Component | Module | Responsibility |
|---|---|---|
| Application factory | `app/main.py` | Creates FastAPI, CORS, startup/shutdown lifecycle, routers, and `/media` static mount |
| Composition root | `app/container.py` | Constructs the model, person filter, event store, event bus, dispatcher, cameras, and media analyzers |
| Settings | `app/core/config.py` | Typed Pydantic settings loaded from YAML, selected profile, `.env`, and environment |
| Model wrapper | `app/engine/oil_engine.py` | Loads YOLO, performs segmentation inference and frame-level post-processing |
| Person filter | `app/engine/person_filter.py` | Detects persons and removes leak candidates on workers |
| ROI filter | `app/engine/roi.py` | Point-in-polygon filtering and asset association |
| Temporal tracker | `app/engine/tracker.py` | Greedy multi-object matching, persistence, confidence, area growth, and state transitions |
| Rendering | `app/engine/rendering.py` | Mask, track, ROI, person, label, banner, and JPEG rendering |
| Video source | `app/engine/video_source.py` | Latest-frame reading, file pacing, end detection, and live-source reconnect |
| Camera use case | `app/services/camera_pipeline.py` | One camera processing thread, alert production, and preview state |
| Media use case | `app/services/media_analyzer.py` | Single-image analysis and queued video jobs |
| Dispatch and storage | `app/services/alert_dispatcher.py`, `event_store.py`, `event_bus.py` | Persistent events/snapshots, live WebSocket fan-out, and notifier delivery |

### 3.2 Frame acquisition

`LatestFrameReader` accepts a numeric webcam index represented as a string, an RTSP URL, or a path:

- Numeric strings such as `"0"` become integer webcam index 0.
- Other values remain strings and are passed to OpenCV `VideoCapture`.
- A background reader thread continuously reads frames and stores only the most recent image and wall-clock timestamp. The consumer receives a copy, so a slow model does not accumulate a FIFO backlog.
- A file path that exists locally is treated as a file. By default file reads are paced using the file FPS, with 25 FPS as fallback when no FPS is reported.
- End-of-file sets `ended=True`; a failed live source marks `connected=False`, releases and reopens capture after `reconnect_seconds`.
- `stop()` sets a stop event and waits up to two seconds for the reader thread.

The camera processing thread separately samples from the newest-frame buffer. It targets `runtime.idle_fps` when there is no active candidate and `runtime.boost_fps` while the tracker has a candidate or higher-level track. Because the reader holds only one frame, reduced processing FPS drops intermediate frames rather than increasing latency.

### 3.3 Segmentation inference and frame-level filtering

`OilLeakEngine` is the only module that imports Ultralytics for the leak model:

1. Resolve device: explicit values are preserved; `auto` selects CUDA device `"0"` when torch reports CUDA available, otherwise `"cpu"`. If torch is not importable, `auto` falls back to CPU.
2. Enable half precision only when requested and not running on CPU.
3. Load the configured file using `YOLO(weights, task="segment")`. Missing weights raise `FileNotFoundError`; the application logs this at startup and continues for API development, while model-required routes return 503.
4. If `warmup=true`, run a zero-valued frame at the configured size.
5. Protect shared model inference with a `threading.Lock`, so multiple camera threads do not call the same model concurrently.
6. Call `predict` with `imgsz`, candidate confidence, device, and `verbose=False`.
7. Convert each model box, confidence, class ID, and `masks.xy` polygon to a `Detection`. Polygon area uses the shoelace formula. Detections with area below `runtime.min_area_px` are ignored.
8. If an ROI filter is passed, test the center of the detection bounding box. Keep only centers within at least one configured ROI and attach the first matching ROI name as `asset_id`.
9. If configured and leak detections exist, apply the person filter.
10. Apply water-overlap and glare/overexposure post-processing.

The API image-analysis path calls `engine.predict(frame)` without a camera-specific ROI filter. The live camera pipeline passes its `RoiFilter`. Uploaded video analysis also calls `engine.predict(frame)` without per-camera ROIs.

#### Water-overlap suppression

The model's water detections are retained as detections but are never tracked as leak candidates. Before returning frame predictions, the engine compares each `oil_leak` and `pipe_leak` box to all water boxes. It drops a leak candidate when:

- box IoU with a water detection is at least `0.35`; and
- water confidence is at least `0.85 * leak_candidate_confidence`.

This check uses bounding boxes, not polygon intersection. It is an additional suppression rule, not a guarantee that every water false positive will disappear.

#### Glare and overexposure suppression

After person filtering, the engine applies additional visual checks to `oil_leak` and `pipe_leak` detections:

- Crop the detection box to the frame. If the polygon is available, make a filled polygon mask and collect inside pixels. A 16-pixel expanded crop and a dilated 15-by-15 mask define neighboring ring pixels.
- Drop the detection if at least 35% of mask pixels have all BGR channels above 215 (`mean(min(B,G,R) > 215) >= 0.35`).
- For a relatively bright mask (median inside gray value above 142), compare the ring. If ring median gray is above 120, inside/ring median gray ratio exceeds 0.83, and the computed amber-channel contrast inside versus outside is below 10, drop the candidate.
- If the detection has no usable polygon, its box pixels are used as the inside region and no polygon ring is available.

These heuristics supplement model and temporal decisions. They can reject real detections under unusual lighting and therefore need site validation.

### 3.4 Person-overlap suppression

`PersonFilter` uses a YOLO26n COCO model, with class 0 treated as `person`. The bare default model name `yolo26n.pt` can be downloaded by Ultralytics on first load. The filter runs only when the leak model returned at least one detection; it does not incur a person inference on empty frames.

For each frame with candidates:

1. Predict COCO person boxes at the leak model's `imgsz`, device, and precision settings, at the configured person confidence.
2. Pad each person box by `person_filter.pad` (default 5% of its width and height in each direction) and clip it to image bounds.
3. Retain current person boxes plus thread-local boxes observed within `hold_seconds` (default 1.0 seconds), to bridge intermittent person-detector misses.
4. Calculate the fraction of a candidate's **box area** inside each padded person box. Drop the candidate if any overlap is at least `max_inside` (default 0.50); keep candidates below that threshold.
5. Return the kept detections and person boxes for optional debug rendering.

The filter is based on box-area overlap, not mask overlap. A candidate that spans a person and nearby floor can be retained if less than the configured fraction of its box is inside the person. The detector is intended as a second barrier alongside hard-negative training, not a replacement for it.

### 3.5 ROI polygon behavior

`RoiFilter` uses ray casting:

- ROIs are configured under a camera as `{name, polygon}`, where each polygon is a list of pixel coordinate pairs.
- A point on a horizontal or vertical polygon edge is considered inside.
- When no ROIs are configured, all points are kept and `asset_id` is null.
- When ROIs exist, the detection's bounding-box center is tested. A center outside all ROIs is dropped; a center inside an ROI is kept and tagged with that ROI's name.
- If ROIs overlap, the first configured matching polygon supplies the asset ID.

ROIs are applied in the live camera model-prediction path. They do not automatically apply to uploaded images or videos. Configure polygons in the coordinate system of the actual camera frame.

### 3.6 Stateful temporal tracking and multi-object matching

The tracker keeps an independent state per camera or uploaded-video job. It accepts only configured `leak_classes` or `stain_classes`. In the shipped config, only `oil_leak` and `pipe_leak` are leak classes; `water` is intentionally excluded.

#### Track association

- For every existing track and relevant detection, compute bounding-box IoU.
- Accept the pair when IoU is at least `match_iou`.
- If IoU is below the threshold, accept a fallback match when the new detection center lies inside the previous track box expanded horizontally by 25% of the previous track width.
- Sort candidate pairs by IoU and greedily consume pairs so one track and one detection are each used at most once per update.
- Unmatched detections start new tracks with increasing integer IDs.
- Unmatched tracks receive a miss marker; tracks are removed when `now - last_seen` exceeds `max_miss_seconds`.

Each track maintains a hit deque up to `persist_window`, a confidence deque up to the same window, the last five detected areas, a class-vote count, current bounding box, asset ID, and last detection. Mean confidence is the arithmetic mean of retained detection confidences; area is the median of retained areas; class is the class with the greatest vote count.

#### Effective shipped default state policy

The following values come from `configs/default.yaml` and are passed into the live/video `TrackerConfig`:

| Setting | Shipped value | Effect |
|---|---:|---|
| `leak_classes` | `oil_leak`, `pipe_leak` | Only these can emit suspected/leak events |
| `stain_classes` | `old_stain` | Special class if ever supplied; it is not one of the model's three output classes |
| `persist_window` | 8 | Number of most recent analyzed frames retained |
| `persist_hits` | 2 | Minimum hit count in the window for suspected state |
| `suspect_conf` | 0.47 | Minimum mean confidence to qualify as persistent |
| `confirm_seconds` | 3 | Minimum suspected duration before leak confirmation |
| `growth_ratio` | 1.15 | 15% growth relative to reference area |
| `confirm_conf` | 0.65 | High-confidence alternative to growth |
| `stain_seconds` | 1800 | 30-minute stable-area threshold for an old stain |
| `stable_tolerance` | 0.05 | Area change above 5% resets the stable timer |
| `match_iou` | 0.10 | Minimum IoU before center fallback |
| `max_miss_seconds` | 5 | Time after last observation before dropping a track |
| `baseline_iou` | 0.50 | IoU with a baseline box to initialize as a known stain |

State transitions in the implementation:

1. **Candidate (0):** new relevant detections begin as candidate tracks. No event is emitted.
2. **Suspected (1):** a candidate qualifies when it has at least `persist_hits` observed hits within the rolling hit deque and mean confidence at least `suspect_conf`. A suspected event is emitted on entry.
3. **Leak (2):** a suspected track confirms after `confirm_seconds`, if mean confidence is at least 0.52 and either smoothed area/reference area is at least `growth_ratio` or mean confidence is at least `confirm_conf`. The level-change event is critical.
4. **Fade/backslide:** while suspected, if hit count falls below `max(1, persist_hits // 2)`, it returns to candidate, clears `suspected_since`, and allows a later suspected event to be emitted again. This is intended to handle fading shadows or water.
5. **Old stain (-1):** a new track overlapping a configured baseline box at `baseline_iou` or higher is initialized as a stain and ignored. A track whose class vote is `old_stain` is also treated as stain. A non-leak track stable for `stain_seconds` is marked stain. A baseline/stain track becomes suspected again if its smoothed area grows to `growth_ratio` or more of its reference area.

There is no global cooldown timer in the tracker or dispatcher. Duplicate suppression is per track and level: the tracker emits a level increase only when it exceeds that track's `max_level_emitted`. A fade back to candidate resets the emission ceiling enough for a later suspected transition. There is no separate per-camera or per-asset cooldown.

#### Configuration discrepancy: code defaults versus YAML defaults

`TrackerConfig()` by itself defaults to a 10-frame window, 8 hits, confidence 0.50, 10 seconds, confidence 0.70, and match IoU 0.20. `configs/default.yaml` overrides these to 8 frames, 2 hits, 0.47, 3 seconds, 0.65, and 0.10, respectively. Live and uploaded-video services construct the tracker from `Settings`, so the YAML values are the runtime values. Unit tests that instantiate bare `TrackerConfig()` exercise its separate Python defaults.

`docs/ALERTS.md` and portions of `docs/ARCHITECTURE.md` still describe an older 8-of-10 persistence rule, 0.50 suspected confidence, 10-second confirmation, and 0.70 confidence threshold. Those are not the current shipped YAML defaults. Verify the effective configuration through `GET /api/v1/model` for model details and the actual config/profile before operational tuning.

### 3.7 Rendering and preview

`rendering.py` paints:

- `oil_leak` in red, `pipe_leak` orange, and `water` cyan/blue for single-image visualization.
- Track-level old stains gray, candidates blue, suspected amber, and confirmed leaks red.
- A polygon fill at 35% opacity for suspected/leak tracks, bounding boxes, track ID, state, and mean confidence.
- A top banner `SUSPECTED LEAK` or `LEAK CONFIRMED` when a track has reached an alert state.
- ROI boundaries and labels when configured.
- Person boxes in purple with `person - ignored` only in debug rendering.
- Candidate/raw outline and person boxes only when `runtime.show_debug=true`; by default the live view is intended to show suspected and leak tracks rather than raw candidates.

Frames are JPEG-encoded with configurable quality, default 85. JPEG encoding failure raises `ValueError` rather than returning an empty image.

## 4. Alert Policy, Event Storage, and Multi-Channel Dispatch

### 4.1 Alert levels and policy

| Tracker code | State | API `level` | Severity | Color | Meaning |
|---:|---|---|---|---|---|
| -1 | Old stain | Not an alert | None | Gray | Stable/known stain, suppressed unless it grows |
| 0 | Candidate | Not an alert | None | Blue | Early track under observation |
| 1 | Suspected | `suspected` | `warning` | `#FFC107` | Persistent candidate; operator should check |
| 2 | Confirmed leak | `leak` | `critical` | `#D32F2F` | Temporal confirmation; escalate to operator |

`app/services/alert_policy.py` maps only codes 1 and 2 into public alerts. It:

- reads title, severity, color, and display labels from `alerts` configuration;
- uses a UUID event ID;
- includes the camera name, ID, optional ROI `asset_id`, dimensions when available, and tracker measurements;
- formats suspected messages as a possible leak being watched;
- formats confirmed messages with class label, asset/camera, growth ratio, duration, and mean confidence;
- uses the supplied timestamp or the track event timestamp.

Water does not reach the tracker under the shipped `leak_classes`. No water `info` alert is implemented; `docs/ALERTS.md` lists this as planned work.

### 4.2 Alert event schema

`AlertEvent` has `schema_version="1.0"` and is the shared payload for JSONL, REST event responses, WebSocket, webhook, and MQTT:

```json
{
  "schema_version": "1.0",
  "event_id": "3f6c1f0e-0b7a-4f53-9d6e-2c1a3f4b5d6e",
  "event_type": "oil_leak.alert",
  "source": "petrovision-oil-engine",
  "timestamp": "2026-12-03T18:30:12.512Z",
  "camera_id": "cam-01",
  "camera_name": "Pump room - north",
  "asset_id": "pump-P101",
  "level": "leak",
  "level_code": 2,
  "severity": "critical",
  "color": "#D32F2F",
  "title": "Leak confirmed: Oil leak",
  "message": "Oil leak at pump-P101 on cam-01: area x1.32 in 14 s (conf 0.81)",
  "detection": {
    "track_id": 4,
    "class_name": "oil_leak",
    "class_label": "Oil leak",
    "confidence": 0.81,
    "bbox": [412.0, 530.5, 690.2, 701.0],
    "area_px": 23110.0,
    "growth_ratio": 1.32,
    "duration_s": 14.2
  },
  "frame_size": {"width": 1280, "height": 720},
  "snapshot_url": "/media/snapshots/3f6c1f0e-0b7a-4f53-9d6e-2c1a3f4b5d6e.jpg"
}
```

Schema details:

- `level` is `suspected` or `leak`; corresponding `level_code` is 1 or 2.
- `severity` is an enum of `info`, `warning`, or `critical`, though current leak policy emits warning/critical only.
- `detection.confidence` is the recent track mean and is constrained to [0, 1].
- `bbox` is `[x1, y1, x2, y2]` in frame pixels.
- `asset_id` is the matching ROI name or null.
- `frame_size` is nullable; it contains width and height when the builder receives a frame shape.
- `snapshot_url` is nullable. If the event is saved without snapshot bytes, the event store clears the URL.
- Use `event_id` as an idempotency key because webhook retries can cause duplicate delivery.

### 4.3 EventStore, snapshots, and JSONL

`EventStore` uses the configured output directory and creates:

- `outputs/events/events.jsonl`: append-only JSONL, one serialized `AlertEvent` per line;
- `outputs/snapshots/{event_id}.jpg`: snapshots associated with live/dispatch events;
- a bounded in-memory deque for fast API filtering, default size 5,000 events.

On startup, it replays existing JSONL lines into the in-memory deque. Unreadable/invalid old lines are skipped, counted, and logged as a warning; valid later lines remain loadable. On save, snapshot bytes are written when supplied, then the JSON event is appended under a lock. A no-snapshot event is stored with `snapshot_url=null`. Event queries return newest-first; filters include camera and severity, with `limit` and `offset`. Snapshot lookup is by event UUID.

The JSONL file is the engine's local record, not a transactional backend database. The file is not rotated by `EventStore`; snapshots are not automatically expired. Production deployments should put outputs on persistent storage and define external retention/rotation.

#### Checked-in event log observation

The inspected `outputs/events/events.jsonl` contains 57 parseable events from `cam-01`, timestamped from 2026-12-03T19:17:13Z through 2026-12-06T18:34:23Z:

| Level/severity | Count |
|---|---:|
| suspected / warning | 42 |
| leak / critical | 15 |
| **Total** | **57** |

Class counts are 54 `oil_leak` and 3 `pipe_leak`. There are no water alert events, consistent with the tracker leak-class configuration. This log is an example of recorded runtime output, not a labeled precision/recall benchmark.

### 4.4 EventBus and WebSocket fan-out

`EventBus` connects camera/service threads to the asyncio WebSocket server:

- The app binds the current asyncio loop during FastAPI startup.
- Each subscriber receives an asyncio queue with maximum size 100 by default.
- Cross-thread publication uses `call_soon_threadsafe`.
- When a client queue is full, the oldest queued event is dropped before adding the newest event. A slow client therefore does not block camera inference.
- WebSocket disconnection unsubscribes its queue.

This is in-process, best-effort live delivery; it is not durable message storage. The JSONL event store remains the local history.

### 4.5 Dispatcher

`AlertDispatcher.dispatch(event, snapshot_jpeg)` performs operations in this order:

1. Save the event and optional snapshot.
2. Log the alert at warning level.
3. Publish to the EventBus.
4. Call each notifier.

Notifier exceptions are caught per channel and logged so a failing integration does not stop other channels or the camera loop. The dispatcher closes notifiers during application shutdown.

### 4.6 Webhook

`WebhookNotifier` is optional and uses the Python standard library:

- Configuration: `notifiers.webhook.enabled`, URL, optional outbound API key, `timeout_s`, and `retries`.
- Setting `OIL_BACKEND_WEBHOOK_URL` enables the webhook automatically unless the generic `OIL__NOTIFIERS__WEBHOOK__ENABLED` variable is explicitly supplied.
- A worker thread reads from a bounded queue of 500 events. If full, the new event is dropped and logged.
- Sends `POST` with JSON body, `Content-Type: application/json`, `User-Agent: petrovision-oil-engine`, and optional `X-API-Key`.
- Default timeout is 5 seconds and default retries are 3. Failures use exponential waits of `min(2 ** attempt, 30)` seconds, then log a final give-up.
- The event is serialized once for delivery. Backend consumers should deduplicate by `event_id`.

### 4.7 MQTT

`MqttNotifier` is optional and imports `paho-mqtt` only when enabled. Install the optional `paho-mqtt>=2.0` dependency before setting `OIL__NOTIFIERS__MQTT__ENABLED=true`.

- Uses MQTT callback API version 2 and client ID `petrovision-oil-engine`.
- Connects asynchronously to configured host and port.
- Publishes the event JSON to `petrovision/oil/{camera_id}/alerts` by default, with QoS 1.
- Publish exceptions are logged and do not escape into the camera loop.
- The MQTT client loop is stopped and disconnected on close.

If MQTT is enabled but `paho-mqtt` is missing, notifier construction logs an error and does not add an MQTT notifier.

## 5. Complete API and WebSocket Specification

### 5.1 Common behavior

- Base URL: `http://<host>:8001`.
- Interactive OpenAPI docs: `/docs`; ReDoc: `/redoc`.
- `GET /health` does not require an API key.
- When `app.api_key` is non-empty, REST routes under `/api/v1/*` require `X-API-Key: <key>`. WebSocket accepts `?api_key=<key>` or the `X-API-Key` header.
- API-key validation uses constant-time `secrets.compare_digest`.
- `/media/*` is mounted as static output and is not placed behind the `/api/v1` router dependency.
- Standard HTTP errors use FastAPI's `{"detail": "..."}` response shape.

### 5.2 Health and model

#### `GET /health`

Public liveness response (`Health`):

```json
{
  "status": "ok",
  "service": "PetroVision 360 - Oil Leak Engine",
  "version": "1.0.0",
  "profile": "default",
  "model_loaded": true,
  "cameras_running": 0
}
```

The route reports process/service status, profile, loaded flag, and running-camera count. It does not prove that the configured source is receiving frames or that the detector is accurate.

#### `GET /api/v1/model`

Requires API key when configured. Returns model weights filename, loaded flag, class names, leak classes, image size, candidate threshold, device, half precision, last measured latency, and whether a person filter is configured.

```json
{
  "weights": "oil_leak_seg_v4.pt",
  "loaded": true,
  "classes": ["oil_leak", "pipe_leak", "water"],
  "leak_classes": ["oil_leak", "pipe_leak"],
  "imgsz": 640,
  "candidate_conf": 0.35,
  "device": "cpu",
  "half": false,
  "last_latency_ms": 42.1,
  "person_filter": true
}
```

### 5.3 Image detection

#### `POST /api/v1/detect/image`

Multipart form:

| Name | Type | Required | Default | Description |
|---|---|---:|---:|---|
| `file` | Upload | Yes | - | `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` image |
| `save_annotated` | Boolean form field | No | `true` | Save a rendered image under processed images |

Example:

```bash
curl -X POST http://localhost:8001/api/v1/detect/image \
  -F "file=@frame.jpg" \
  -F "save_annotated=true"
```

Response schema `ImageAnalysis`:

```json
{
  "image_id": "7f9d1b3d-1111-4111-8111-111111111111",
  "width": 1280,
  "height": 720,
  "leak_found": true,
  "detections": [
    {
      "class_name": "oil_leak",
      "confidence": 0.81,
      "bbox": [412.0, 530.5, 690.2, 701.0],
      "area_px": 23110.0,
      "asset_id": null,
      "polygon": [[412.0, 620.0], [690.0, 701.0], [640.0, 670.0]]
    }
  ],
  "latency_ms": 42.1,
  "annotated_image_url": "/media/processed/images/7f9d1b3d-1111-4111-8111-111111111111.jpg"
}
```

Each `DetectionOut` has `class_name`, `confidence`, `bbox`, `area_px`, nullable `asset_id`, and nullable polygon coordinates. `leak_found` is true if any `oil_leak` or `pipe_leak` has confidence at least `tracker.suspect_conf`; it is a single-image threshold, not a temporal alert. No track, event, or alert is created by this endpoint.

The implementation validates filename suffix, reads the upload bytes, checks the configured upload limit, decodes with OpenCV, and returns 422 when the image cannot be decoded. Image bytes are read before the size check, so large-image upload handling can consume memory up to the incoming request body size; reverse-proxy limits should also be configured.

### 5.4 Video analysis jobs

#### `POST /api/v1/detect/video`

Returns HTTP 202 after writing a bounded upload to `outputs/uploads/` and submitting a background job.

| Multipart field | Type | Required | Default | Description |
|---|---|---:|---:|---|
| `file` | Upload | Yes | - | `.mp4`, `.avi`, `.mov`, `.mkv` video |
| `publish_events` | Boolean form field | No | `false` | If true, dispatch events to store, EventBus, and configured notifiers |

Example:

```bash
curl -X POST http://localhost:8001/api/v1/detect/video \
  -F "file=@clip.mp4" \
  -F "publish_events=false"
```

Without `publish_events=true`, the job still runs the temporal tracker and returns events in its result. It writes job-specific snapshots under `outputs/processed/videos/{job_id}_snapshots/` and includes those paths in returned event URLs, but does not publish those events to the shared event store, WebSocket, or external notifier.

Upload handling reads in 1 MiB chunks and enforces `storage.max_upload_mb` while writing. If the limit is exceeded, it closes and deletes the partial upload and returns 413. Video readability is determined asynchronously by OpenCV; an unreadable file can be accepted with 202 and later end in job status `failed` with an error message.

#### `GET /api/v1/jobs`

Requires the model-ready dependency in the current router, even though it only lists in-memory jobs. Returns all known `VideoJob` entries newest first. Job history is not durable across service restarts.

#### `GET /api/v1/jobs/{job_id}`

Requires the model-ready dependency. Returns one `VideoJob`, or 404 for an unknown ID.

`VideoJob` fields:

| Field | Type/meaning |
|---|---|
| `job_id` | UUID |
| `status` | `queued`, `running`, `done`, or `failed` |
| `filename` | Original uploaded filename |
| `created_at`, `finished_at` | UTC timestamps; finish time nullable |
| `progress` | Float from 0 to 1; updated periodically and set to 1 on success |
| `error` | Nullable failure text |
| `result` | Nullable `VideoAnalysis` |

`VideoAnalysis` contains `frames_analysed`, `duration_s`, `analysed_fps`, `leak_confirmed`, `max_level` (`none`, `suspected`, `leak`), alert list, and nullable `processed_video_url`.

Example queued response from `POST /api/v1/detect/video`:

```json
{
  "job_id": "7f9d1b3d-1111-4111-8111-111111111111",
  "status": "queued",
  "filename": "clip.mp4",
  "created_at": "2026-12-06T18:34:23Z",
  "finished_at": null,
  "progress": 0.0,
  "error": null,
  "result": null
}
```

When complete, `result` contains the `VideoAnalysis` fields above; its `alerts` entries use the `AlertEvent` schema in section 4.2. Identifiers, timestamps, and measurements in API examples are illustrative, not benchmark results.

Processing details:

- The manager has one worker thread (`max_workers=1`), so jobs are serialized.
- Source FPS defaults to 25 if OpenCV does not report it.
- Sampling step is `max(1, round(source_fps / runtime.video_fps))`; output FPS is source FPS divided by that step.
- Tracker timestamps use video time rather than wall-clock processing time.
- Output writer tries `avc1` first and `mp4v` second.
- The uploaded source file is deleted in the worker's `finally` block, whether processing succeeds or fails. The processed output is retained.
- Progress is updated every 10 analyzed frames when total source frame count is known.

### 5.5 Camera endpoints and response schemas

#### `GET /api/v1/cameras`

Returns `{"items": [CameraStatus, ...]}` for configured cameras.

Example response:

```json
{
  "items": [
    {
      "camera_id": "cam-01",
      "name": "Laptop webcam",
      "source": "0",
      "state": "running",
      "fps": 9.8,
      "latency_ms": 42.1,
      "frames_analysed": 1250,
      "active_tracks": 1,
      "current_level": "suspected",
      "events_emitted": 1,
      "started_at": "2026-12-06T18:00:00Z",
      "last_event_at": "2026-12-06T18:02:14Z",
      "error": null
    }
  ]
}
```

This is a representative shape, not live service state.

#### `GET /api/v1/cameras/{camera_id}`

Returns one configured camera status. Unknown configured ID -> 404.

#### `POST /api/v1/cameras/{camera_id}/start`

Requires the model-ready dependency. Optional JSON body:

```json
{"source": "rtsp://camera-host:554/stream1"}
```

`source` may be a webcam index string, RTSP URL, or file path. Omitted body/source uses the configured camera source. Starting an already-running pipeline with no source change returns its current status; changing the source stops and replaces the current pipeline. Unknown camera -> 404. The route can return while the worker is in `starting`; use status to determine later state.

#### `POST /api/v1/cameras/{camera_id}/stop`

Stops an existing pipeline; if none exists, returns a stopped status. Unknown camera -> 404. The route does not require model loading.

#### `GET /api/v1/cameras/{camera_id}/frame`

Returns latest JPEG bytes with `Cache-Control: no-store`; 404 for an unknown camera or before a frame is available.

#### `GET /api/v1/cameras/{camera_id}/stream`

Returns `multipart/x-mixed-replace; boundary=frame` MJPEG. The camera must already be running; otherwise returns 409. It emits the latest JPEG at `runtime.preview_fps` (minimum scheduling rate of 1 FPS) and stops when the pipeline stops.

`CameraStatus` fields:

| Field | Meaning |
|---|---|
| `camera_id`, `name` | Configured identity |
| `source` | Source string with RTSP password masked when it matches the credential URL pattern |
| `state` | `stopped`, `starting`, `running`, `reconnecting`, `ended`, or `error` |
| `fps` | Smoothed measured processing rate |
| `latency_ms` | Last shared engine latency |
| `frames_analysed` | Processed frame count |
| `active_tracks` | Current tracker track count |
| `current_level` | Worst active level visible as `none`, `suspected`, or `leak` |
| `events_emitted` | Number of events dispatched by the pipeline |
| `started_at`, `last_event_at` | Nullable timestamps |
| `error` | Nullable exception text when pipeline enters error |

One `StreamManager` holds one pipeline per configured camera ID. Each live camera gets a `CameraPipeline` thread and its own tracker/ROI, while all pipelines share the same locked model instance. `stop_all()` is called on application shutdown. Camera source passwords should never be placed in committed configuration; status masks credentials matching a `scheme://user:password@host` pattern.

### 5.6 Event routes

#### `GET /api/v1/events`

Query parameters:

| Parameter | Type | Default | Constraints |
|---|---|---:|---|
| `camera_id` | string | null | Optional exact camera filter |
| `severity` | `info`, `warning`, `critical` | null | Optional severity filter |
| `limit` | integer | 50 | 1-500 |
| `offset` | integer | 0 | Must be non-negative |

Returns `{"total": <filtered_count>, "items": [AlertEvent, ...]}` newest first. The total is computed over the current in-memory event index, bounded by `storage.keep_events`.

Each `items` entry is the `AlertEvent` JSON object documented in section 4.2, including event identity, timestamp, camera and asset identifiers, level and severity, detection measurements, frame size, and nullable snapshot URL. The alert payload in section 4.2 is the response shape used by both the list and single-event routes.

#### `GET /api/v1/events/{event_id}`

Returns one `AlertEvent`; 404 if not found in the in-memory index.

#### `GET /api/v1/events/{event_id}/snapshot`

Returns `image/jpeg`; 404 if the snapshot path is absent.

Static snapshots are also served under `/media/snapshots/{event_id}.jpg` when present.

### 5.7 WebSocket alerts

#### `WS /ws/alerts`

Optional query parameters:

- `camera_id`: deliver only matching camera events. Nonmatching messages are dequeued and discarded for that connection.
- `api_key`: alternative to `X-API-Key` header when a service API key is configured.

Example:

```text
ws://localhost:8001/ws/alerts?camera_id=cam-01&api_key=YOUR_KEY
```

Each event is sent as the serialized `AlertEvent` JSON. Every 30 seconds without an event the server sends `{"type":"ping"}`. Invalid/missing credentials close the connection with WebSocket policy violation status. On disconnect, the subscription is removed.

### 5.8 Media route

FastAPI mounts `settings.outputs_path` at `/media/`. This serves snapshots, annotated images, processed videos, and other files under the configured output tree. It is a static-file mount and does not use the REST API-key dependency.

### 5.9 HTTP error reference

| Status | Meaning |
|---:|---|
| 401 | Missing or invalid REST API key |
| 404 | Unknown camera/job/event or missing requested frame/snapshot |
| 409 | Requested camera MJPEG stream is not running |
| 413 | Upload exceeds configured maximum |
| 415 | Filename suffix is not in the accepted image/video suffix list |
| 422 | Image cannot be decoded; for video, unreadability is usually reported asynchronously as failed job |
| 503 | Model weights are missing when a model-required endpoint attempts to load them |

## 6. Configuration and Deployment Reference

### 6.1 Configuration loading precedence

`app/core/config.py` loads and validates:

1. `configs/default.yaml`;
2. `configs/profiles/{profile}.yaml`, where profile comes from `OIL_PROFILE` or the explicit loader argument;
3. direct `OIL_*` variables, then generic `OIL__SECTION__KEY` nested overrides.

The `.env` reader is intentionally minimal: it handles non-empty `KEY=VALUE` lines, ignores comments/blank lines, strips surrounding quotes, and uses `os.environ.setdefault`, so an already-set process variable wins. YAML parsing is used for environment values, allowing numeric, Boolean, list, and null values. Unknown profiles fail with `FileNotFoundError`; Pydantic validation catches invalid setting types.

Direct variables implemented by the settings loader:

| Variable | Setting |
|---|---|
| `OIL_HOST` | `app.host` |
| `OIL_PORT` | `app.port` |
| `OIL_LOG_LEVEL` | `app.log_level` |
| `OIL_API_KEY` | `app.api_key` |
| `OIL_MODEL_WEIGHTS` | `model.weights` |
| `OIL_MODEL_DEVICE` | `model.device` |
| `OIL_OUTPUTS_DIR` | `storage.outputs_dir` |
| `OIL_BACKEND_WEBHOOK_URL` | `notifiers.webhook.url` |
| `OIL_BACKEND_API_KEY` | `notifiers.webhook.api_key` |
| `OIL_PROFILE` | Profile selection |
| `OIL_CAMERA_SOURCE` | First configured camera's `source` |

Generic override examples:

```text
OIL__RUNTIME__IDLE_FPS=3
OIL__TRACKER__CONFIRM_SECONDS=15
OIL__NOTIFIERS__MQTT__ENABLED=true
```

An empty direct variable is ignored because direct overrides are applied only when its value is truthy. A configured webhook URL enables webhooks automatically unless the generic webhook-enabled override is present.

### 6.2 Complete `configs/default.yaml` reference

#### `app`

| Key | Shipped value | Description |
|---|---|---|
| `name` | `PetroVision 360 - Oil Leak Engine` | Service title |
| `version` | `1.0.0` | API version label |
| `host` | `0.0.0.0` | Listen on all interfaces |
| `port` | `8001` | HTTP port |
| `log_level` | `INFO` | Console log level |
| `api_key` | null | No API-key protection until configured |
| `cors_origins` | `["*"]` | Permissive CORS; restrict before production exposure |

#### `model`

| Key | Shipped value | Description |
|---|---|---|
| `weights` | `app/models/weights/oil_leak_seg_v4.pt` | Current segmentation weight path |
| `imgsz` | 640 | YOLO inference image size |
| `candidate_conf` | 0.35 | Low candidate threshold; temporal/filter stages reduce noise |
| `device` | `auto` | Select CUDA 0 if available, else CPU |
| `half` | true | FP16 requested; runtime disables half on CPU |
| `classes` | `[oil_leak, pipe_leak, water]` | Ordered model classes |
| `warmup` | true | Run a zero frame on load |

#### `person_filter`

| Key | Shipped value | Description |
|---|---|---|
| `enabled` | true | Enable person suppression |
| `weights` | `yolo26n.pt` | COCO person detector |
| `conf` | 0.35 | Person detector threshold |
| `max_inside` | 0.50 | Drop leak candidate when at least this fraction of its box is inside a person box |
| `pad` | 0.05 | Relative person-box padding |
| `hold_seconds` | 1.0 | Person-box temporal memory |

#### `runtime`

| Key | Shipped value | Description |
|---|---:|---|
| `idle_fps` | 5 | Camera sampling with no tracked candidate |
| `boost_fps` | 10 | Sampling while a track is active |
| `video_fps` | 10 | Target uploaded-video analysis FPS |
| `min_area_px` | 150 | Minimum polygon area |
| `jpeg_quality` | 85 | JPEG output quality |
| `preview_fps` | 10 | MJPEG pacing |
| `show_debug` | false | Draw only alert-state tracks by default; true adds candidates/raw masks/person boxes |

#### `tracker`

| Key | Shipped value |
|---|---|
| `leak_classes` | `[oil_leak, pipe_leak]` |
| `stain_classes` | `[old_stain]` |
| `persist_window` | 8 |
| `persist_hits` | 2 |
| `suspect_conf` | 0.47 |
| `confirm_seconds` | 3 |
| `growth_ratio` | 1.15 |
| `confirm_conf` | 0.65 |
| `stain_seconds` | 1800 |
| `stable_tolerance` | 0.05 |
| `match_iou` | 0.10 |
| `max_miss_seconds` | 5 |
| `baseline_iou` | 0.50 |

#### `alerts`

- Suspected: severity `warning`, amber `#FFC107`, title `Suspected leak`.
- Confirmed leak: severity `critical`, red `#D32F2F`, title `Leak confirmed`.
- Class labels: `Oil leak`, `Pipe leak / drip`, `Water`.

#### `storage`

- `outputs_dir: outputs`
- `max_upload_mb: 200` (the implementation multiplies by 1 MiB)
- `keep_events: 5000` in-memory event index entries

#### `notifiers`

- Webhook defaults to disabled, URL/key null, timeout 5 seconds, retries 3.
- MQTT defaults disabled, host `127.0.0.1`, port 1883, topic `petrovision/oil/{camera_id}/alerts`.

#### `cameras`

The default configuration defines `cam-01`, name `Laptop webcam`, source `"0"`, `autostart=false`, reconnect 3 seconds, empty `rois`, and empty `baseline_boxes`.

ROI format:

```yaml
rois:
  - name: pump-P101
    polygon: [[400, 500], [900, 500], [900, 1000], [400, 1000]]
```

Baseline format:

```yaml
baseline_boxes:
  - [x1, y1, x2, y2]
```

Coordinates are pixels in the relevant camera frame.

### 6.3 Profiles

#### Laptop profile

`configs/profiles/laptop.yaml`:

- `app.log_level=DEBUG`;
- model `device=auto`;
- runtime idle/boost rates 3 and 6 FPS;
- `cam-01` webcam source `"0"` and `autostart=true`.

Values not explicitly overridden are inherited from `default.yaml`.

#### Edge profile

`configs/profiles/edge.yaml`:

- weights path `app/models/weights/oil_leak_seg_v1.engine`;
- device `"0"`, half true;
- runtime idle/boost FPS 5/10;
- webhook timeout 3 seconds and retries 5;
- `cam-01` name `MC200 - pump area`, RTSP-like source placeholder, autostart true, reconnect 5 seconds.

This profile retains the older `v1.engine` filename. For the current v4 deployment, explicitly set `OIL_MODEL_WEIGHTS` to the v4 checkpoint or a v4-derived target-device engine. A TensorRT engine must be built on the target GPU/TensorRT stack.

### 6.4 `.env.example` and repository discrepancies

`.env.example` defaults to `OIL_PROFILE=laptop`, host `0.0.0.0`, port 8001, log level INFO, blank inbound API key, device auto, webcam source 0, and blank outbound webhook URL/key.

It currently names `app/models/weights/oil_leak_seg_v3.pt` in `OIL_MODEL_WEIGHTS`, while `configs/default.yaml` and the checked-out project weight path use `oil_leak_seg_v4.pt`. This is a material stale example value. Set the value to v4 when copying the file for the current model.

The file includes examples for generic nested overrides but does not set them by default. Keep `.env` out of source control; never put camera passwords or production API keys in documentation or committed YAML.

### 6.5 Local setup: Windows

Intended project Python range in the runtime requirements is Python 3.10-3.12. CI and the Docker image use 3.11.

```powershell
cd petrovision-oil-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For tests and lint:

```powershell
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

Set the effective model path in `.env`:

```text
OIL_MODEL_WEIGHTS=app/models/weights/oil_leak_seg_v4.pt
```

The v4 weight must be present in `app/models/weights/`. A service can start without the model for backend/API development, but model-required routes return 503 until the model loads. Ultralytics may download `yolo26n.pt` for person filtering on first use if it is not present locally.

### 6.6 Local setup: Linux/macOS

```bash
cd petrovision-oil-engine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

For Jetson, use the JetPack-provided PyTorch/OpenCV builds as appropriate; the generic pip dependencies are not a substitute for matching the installed CUDA, TensorRT, and OpenCV environment.

### 6.7 Dependency manifests

`requirements.txt` runtime packages:

- `fastapi>=0.115`
- `uvicorn[standard]>=0.30`
- `python-multipart>=0.0.9`
- `pydantic>=2.7`
- `pyyaml>=6.0`
- `numpy>=1.26`
- `opencv-python>=4.9`
- `ultralytics>=8.4.0` (YOLO26 support; pulls torch)

Optional commented packages:

- `paho-mqtt>=2.0` for MQTT;
- `onnxruntime>=1.18` for ONNX CPU inference;
- `openvino>=2024.0` for Intel CPU/iGPU.

`requirements-dev.txt` includes FastAPI/Uvicorn, multipart, Pydantic, PyYAML, NumPy, OpenCV, HTTPX, pytest, and Ruff, but intentionally omits torch/Ultralytics because tests use a fake model. Use the regular OpenCV package, not `opencv-python-headless`, for the desktop-window demo.

`pyproject.toml` requires Python >=3.10, configures Ruff line length 120, target Python 3.10, selected lint rules `E,F,W,I,B,UP`, ignores `B008` for the FastAPI `Depends` pattern, and configures pytest to use `tests/` with quiet output.

### 6.8 Start Uvicorn

With the active virtual environment:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

Or run the module, which reads host and port from settings:

```bash
python -m app.main
```

Useful URLs:

- `http://localhost:8001/docs`
- `http://localhost:8001/redoc`
- `http://localhost:8001/health`

### 6.9 Docker and Compose

The `Dockerfile` builds a CPU-oriented Python 3.11 slim image:

- installs `libgl1` and `libglib2.0-0`;
- installs CPU PyTorch/torchvision from the PyTorch CPU wheel index;
- installs `requirements.txt`;
- copies `app`, `configs`, and `scripts`;
- creates an unprivileged `appuser`;
- exposes 8001 and defines an HTTP health check against `/health`;
- runs Uvicorn on `0.0.0.0:8001`.

The image does not copy training data, local outputs, or model weights. `docker-compose.yml`:

- builds `petrovision/oil-engine:1.0.0`;
- reads `.env`;
- defaults `OIL_PROFILE` to `default` if not set;
- maps host port 8001 to container port 8001;
- mounts `./app/models/weights` read-only at `/app/app/models/weights`;
- mounts `./outputs` at `/app/outputs`;
- restarts unless stopped.

Run:

```powershell
Copy-Item .env.example .env
# Set OIL_MODEL_WEIGHTS to the v4 checkpoint and select a suitable profile.
docker compose up --build -d
curl http://localhost:8001/health
```

Docker Desktop on Windows cannot directly access the host laptop webcam through this compose configuration. Use an RTSP source or run the service natively.

The supplied Dockerfile is CPU-only. GPU/Jetson deployment requires a compatible NVIDIA/L4T/CUDA base image and target-native packages; the generic compose configuration does not add GPU runtime configuration.

### 6.10 Edge/TensorRT deployment

The deployment notes target an NVIDIA Jetson and a Mercusys MC200 camera:

1. Install a supported JetPack version and its matching PyTorch/OpenCV libraries.
2. Install compatible Ultralytics/FastAPI dependencies.
3. Place the v4 `.pt` checkpoint on the device.
4. Export TensorRT on the target:

```bash
python scripts/export_model.py \
  --weights app/models/weights/oil_leak_seg_v4.pt \
  --format engine
```

5. Configure `OIL_PROFILE=edge`, then override the stale profile's `v1.engine` path with the v4-derived engine path. Configure `OIL_CAMERA_SOURCE` with the RTSP source, webhook, API key, and site ROIs.
6. Capture target-camera frames and benchmark them before commissioning.

An engine file is tied to the GPU architecture and TensorRT version used to build it and should not be treated as a portable model artifact.

### 6.11 Production checklist

- Set `OIL_API_KEY` and limit `cors_origins` to trusted dashboard origins.
- Ensure the effective segmentation weight is the intended v4 `.pt` or device-local v4 export.
- Review current tracker thresholds against `configs/default.yaml`; do not rely on stale `docs/ALERTS.md` values.
- Keep camera passwords and service keys in environment configuration only.
- Configure and validate per-camera ROIs and baseline stain boxes.
- Validate the model on the exact camera, position, resolution, lighting, rain/night conditions, and relevant oil/water scenes.
- Test webhook and MQTT delivery and idempotent backend handling.
- Mount persistent storage for events, snapshots, uploads, and processed media.
- Define log/snapshot/event retention and monitor disk usage.
- Benchmark inference latency on the target hardware.
- Confirm camera reconnect behavior and failed-stream alarms operationally.

## 7. CLI Scripts, Operational Tooling, and Automated Tests

### 7.1 `scripts/run_live.py`

Runs the same live `CameraPipeline`, tracker, alert dispatcher, and outputs as the server, but displays frames in a local OpenCV window.

```bash
python scripts/run_live.py
python scripts/run_live.py --profile laptop
python scripts/run_live.py --camera cam-01 --source path/to/video.mp4
python scripts/run_live.py --profile edge --source "rtsp://user:password@camera/stream"
python scripts/run_live.py --weights app/models/weights/oil_leak_seg_v4.pt
```

Arguments: `--profile`, `--camera`, `--source`, `--weights`. Press `q` to quit or `s` to save the current annotated frame under `outputs/captures/`. A GUI-capable OpenCV build is required; the script reports a targeted message if a headless build is installed. It loads the configured model and uses the configured alert/notifier wiring.

### 7.2 `scripts/diagnose_frame.py`

Runs leak prediction on one image, runs the person detector separately, reports every raw candidate's class/confidence/box/mask area and person-overlap fraction, marks each candidate kept or dropped, and optionally writes an annotated diagnosis.

```bash
python scripts/diagnose_frame.py frame.jpg
python scripts/diagnose_frame.py frame.jpg --save outputs/captures/diagnosis.jpg
```

The script deliberately runs the leak model without the integrated person filter first so the person suppression can be inspected. It is a single-frame diagnostic; it does not run ROIs or temporal tracking. Invalid images terminate with a clear message.

### 7.3 `scripts/benchmark.py`

Measures preprocessing, inference, postprocessing, and end-to-end latency over repeated predictions:

```bash
python scripts/benchmark.py \
  --weights app/models/weights/oil_leak_seg_v4.pt \
  --images outputs/captures/site \
  --imgsz 640 \
  --device 0 \
  --n 200
```

Arguments include `--weights`, `--images` (required; `.jpg` and `.png` files), `--imgsz` (640), `--device` (`0` by default), and `--n` (200 runs). It warms up on up to 10 frames and uses up to 50 sorted images from the directory. It reports mean and p95 for each stage and approximate FPS. Its code default weight remains the stale v1 path; pass an explicit v4 path for current evaluation. This script benchmarks the raw model call and is not an end-to-end camera-pipeline benchmark.

### 7.4 `scripts/export_model.py`

Exports the current configured or explicitly selected weights to `engine`, `onnx`, `openvino`, or `tflite`:

```bash
python scripts/export_model.py --weights app/models/weights/oil_leak_seg_v4.pt --format engine
python scripts/export_model.py --weights app/models/weights/oil_leak_seg_v4.pt --format onnx
python scripts/export_model.py --format engine --int8 --data path/to/data.yaml
python scripts/export_model.py --format engine --validate --data path/to/data.yaml
```

Options: `--weights`, `--format`, `--imgsz`, `--int8`, `--data`, `--validate`. Engine exports use FP16 unless `--int8` is selected; INT8 requires calibration data. ONNX uses simplification; OpenVINO requests half precision. `--validate` requires a data YAML and evaluates the exported segmentation model on the test split, reporting mask mAP50 and mAP50-95. Revalidate quantized exports and do not accept a material accuracy regression without operational review.

### 7.5 `scripts/capture_frames.py`

Collects site footage from an RTSP URL, webcam index, or video file:

```bash
python scripts/capture_frames.py \
  --source "rtsp://user:password@camera/stream" \
  --out outputs/captures/site \
  --every 2 \
  --max 100
python scripts/capture_frames.py --source 0 --out outputs/captures/test --show
```

Options: `--source` and `--out` required; `--every` defaults to 2 seconds and 0 means manual saves only; `--max` defaults to 2,000 images; `--show` opens a window where `s` saves and `q` exits. On read failure, it attempts to reconnect after two seconds. Images use JPEG quality 95 and timestamp-based filenames. For later dataset construction, collect representative oil, water, shadows, clean floor, night, and other relevant scenes from the production viewpoint; split by scene rather than adjacent random frames.

### 7.6 `scripts/send_test_alert.py`

Builds a synthetic `AlertEvent` without a camera, GPU, or model and either prints it or posts it to a webhook:

```bash
python scripts/send_test_alert.py --print
python scripts/send_test_alert.py --url http://localhost:8000/api/alerts
python scripts/send_test_alert.py --url http://localhost:8000/api/alerts \
  --level suspected --class-name pipe_leak --api-key KEY
```

Options: `--url`, `--api-key`, `--level suspected|leak` (default leak), `--class-name oil_leak|pipe_leak` (default oil), and `--print`. It uses a test camera `cam-test`, asset `pump-P101`, and fixed sample track measurements. The test notifier call uses a single attempt.

### 7.7 Test suite modules and coverage

Tests use fake engines and temporary output directories. They do not require a GPU, Ultralytics, or the real weight file. `requirements-dev.txt` includes the FastAPI test dependencies.

| Test module | Coverage |
|---|---|
| `tests/conftest.py` | Temporary settings/output path, fake deterministic engine, and shared fixtures |
| `tests/test_api.py` | Health/model endpoints, image upload and annotations, bad suffix rejection, asynchronous video job state/results, cameras/events, and API-key enforcement with public health |
| `tests/test_alerts.py` | Critical/warning policy, message and frame fields, schema round-trip, JSONL persistence/filtering/reload, missing snapshot URL handling, notifier isolation, and RTSP password masking |
| `tests/test_config.py` | Valid default config, laptop/edge profile merging, direct/generic environment overrides, webhook auto-enable, camera source override, and unknown-profile failure |
| `tests/test_person_filter.py` | Person overlap fractions, mask suppression while retaining floor detections, box padding/clipping, engine integration, no person inference on empty detections, and one-second person memory |
| `tests/test_roi.py` | Point-in-polygon including border, ROI asset tagging, no-ROI behavior, and polygon area |
| `tests/test_services.py` | Image analyzer output, video-job events/processed file and cleanup, publish-disabled history behavior, and live camera pipeline fed by a video file |
| `tests/test_tracker.py` | Growing leak, flicker, stable low-confidence suspected state, baseline stain then growth, water ignored, and pipe leak tracking |

Run:

```bash
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

CI in `.github/workflows/ci.yml` uses Ubuntu, Python 3.11, installs `libgl1` and development requirements, then runs `ruff check .` and `pytest`.

## 8. Demo Validation and Processed Outputs Catalog

### 8.1 Processed videos

All paths below are relative to the `petrovision-oil-engine/` project directory. They are existing local output assets and should be opened or downloaded using their path. The file names identify their intended scenario; a filename is not a substitute for a fresh numerical model benchmark.

| Demo asset | Purpose/catalog description |
|---|---|
| `outputs/processed/videos/oil_leak.mp4` | Processed oil-leak demonstration video |
| `outputs/processed/videos/oil_leak2.mp4` | Second processed oil-leak demonstration |
| `outputs/processed/videos/oil_leak3.mp4` | Third processed oil-leak demonstration |
| `outputs/processed/videos/water_test.mp4` | Water false-positive suppression demonstration |

Links:

- [Open oil_leak.mp4](../outputs/processed/videos/oil_leak.mp4)
- [Open oil_leak2.mp4](../outputs/processed/videos/oil_leak2.mp4)
- [Open oil_leak3.mp4](../outputs/processed/videos/oil_leak3.mp4)
- [Open water_test.mp4](../outputs/processed/videos/water_test.mp4)

Markdown renderers that support HTML video can embed the files:

```html
<video src="../outputs/processed/videos/oil_leak.mp4" controls width="720"></video>
<video src="../outputs/processed/videos/oil_leak2.mp4" controls width="720"></video>
<video src="../outputs/processed/videos/oil_leak3.mp4" controls width="720"></video>
<video src="../outputs/processed/videos/water_test.mp4" controls width="720"></video>
```

### 8.2 Snapshot galleries

The checked output directories contain:

#### `outputs/processed/videos/snapshots_oil_leak/`

- `oil_leak.jpg`
- `oil_leak1.jpg`

#### `outputs/processed/videos/snapshots_oil_leak2/`

- `oil_leak.jpg`
- `oil_leak2.jpg`
- `oil_leak3.jpg`
- `oil_leak4.jpg`
- `oil_leak5.jpg`
- `ol_leak1.jpg` (the existing filename uses `ol`, not `oil`)

#### `outputs/processed/videos/snapshots_oil_leak3/`

- `oil_leak.jpg`
- `oil_leak1.jpg`
- `oil_leak3.jpg`

The saved annotations illustrate the alert progression and also expose examples that should be reviewed rather than treated as independent proof of accuracy:

- The first demo's snapshots show a refinery scene with workers and a growing oil-like pool. `oil_leak.jpg` is labeled suspected at confidence 0.53; `oil_leak1.jpg` shows a confirmed overlay at 0.85.
- The second demo's gallery includes close-up, red-lit/reflective imagery with narrow suspected boxes, as well as a broad floor-pool mask marked confirmed at 0.67. The close-ups are useful examples of difficult appearance conditions and possible false alarms; they should not be described as clean true-positive evidence without ground-truth labels.
- The third demo shows a pipe outlet with a small suspected puddle at 0.57 (`oil_leak1.jpg`) and a larger confirmed pool at 0.70 (`oil_leak3.jpg`). `oil_leak.jpg` is an additional unannotated source frame. These are visual examples of state progression and mask rendering.
- The gallery naming is irregular (`ol_leak1.jpg` in the second directory), and image numbering does not establish exact frame order or elapsed time.

Inline image references:

![Oil leak snapshot, first demo](../outputs/processed/videos/snapshots_oil_leak/oil_leak.jpg)
![Oil leak snapshot, first demo, second image](../outputs/processed/videos/snapshots_oil_leak/oil_leak1.jpg)

![Oil leak snapshot, second demo](../outputs/processed/videos/snapshots_oil_leak2/oil_leak.jpg)
![Oil leak snapshot, second demo, image 2](../outputs/processed/videos/snapshots_oil_leak2/oil_leak2.jpg)
![Oil leak snapshot, second demo, image 3](../outputs/processed/videos/snapshots_oil_leak2/oil_leak3.jpg)
![Oil leak snapshot, second demo, image 4](../outputs/processed/videos/snapshots_oil_leak2/oil_leak4.jpg)
![Oil leak snapshot, second demo, image 5](../outputs/processed/videos/snapshots_oil_leak2/oil_leak5.jpg)
![Oil leak snapshot, second demo, existing filename ol_leak1](../outputs/processed/videos/snapshots_oil_leak2/ol_leak1.jpg)

![Oil leak snapshot, third demo](../outputs/processed/videos/snapshots_oil_leak3/oil_leak.jpg)
![Oil leak snapshot, third demo, image 1](../outputs/processed/videos/snapshots_oil_leak3/oil_leak1.jpg)
![Oil leak snapshot, third demo, image 3](../outputs/processed/videos/snapshots_oil_leak3/oil_leak3.jpg)

The gallery files are separate image artifacts from the uploaded-video job snapshot naming scheme. Do not assume their names correspond to the runtime-generated job UUID naming scheme.

### 8.3 Event and snapshot output tree

Current observed output areas:

```text
outputs/
├── events/
│   └── events.jsonl
├── snapshots/
│   └── <event UUID>.jpg
└── processed/
    └── videos/
        ├── oil_leak.mp4
        ├── oil_leak2.mp4
        ├── oil_leak3.mp4
        ├── water_test.mp4
        ├── snapshots_oil_leak/
        ├── snapshots_oil_leak2/
        └── snapshots_oil_leak3/
```

The inspected tree contains 13 UUID-named live/event snapshots in `outputs/snapshots/`, 11 demo gallery images, 4 processed MP4 videos, the event JSONL file, and the output placeholder. Runtime services can additionally create `outputs/uploads/`, `outputs/processed/images/`, `outputs/processed/videos/{job_id}.mp4`, and job-specific `{job_id}_snapshots/`.

### 8.4 Reading demo results correctly

- The videos are visual demonstrations of processed output; the repository does not include a machine-readable per-video evaluation report tying each demo to one checkpoint checksum, exact threshold set, or ground-truth labels.
- `water_test.mp4` is cataloged as the water false-positive suppression test. Its presence does not by itself establish a quantified water false-positive rate; use a labeled site evaluation for that.
- The event log contains a range of warning and critical oil/pipe events and illustrates the deployed event schema. It is operational output, not an independent benchmark.
- Before a production acceptance decision, record the model checksum, effective YAML/profile/environment, test-set identities, confidence thresholds, class-level recall, false alarms per camera-hour, end-to-end processing latency, and environmental conditions.

## 9. Related Documents and Project Inventory

| Path | Purpose |
|---|---|
| `README.md` | Project quick start, overview, and selected API/deployment guidance |
| `docs/FULL_DOCUMENTATION.md` | This master engineering reference |
| `docs/MODEL_CARD.md` | Model-card measurements and limitations, currently titled for v1 |
| `docs/ARCHITECTURE.md` | Layering, live processing flow, and threading |
| `docs/API.md` | Earlier API and backend integration reference |
| `docs/ALERTS.md` | Earlier alert-level guidance; includes thresholds that differ from current YAML |
| `docs/DEPLOYMENT.md` | Laptop, Docker, Jetson, and MC200 deployment notes |
| `training/README.md` | Kaggle training reproduction and UCF review workflow |
| `training/notebooks/petrovision-oil-engine.ipynb` | Executable data/model iteration notebook |
| `training/data_review/` | UCF curation decisions and image-grid/spot-check utilities |
| `configs/` | Base settings and laptop/edge profiles |
| `app/` | FastAPI application, model inference, tracking, services, schemas, and routes |
| `scripts/` | Live demo, diagnostics, capture, export, benchmark, and alert utilities |
| `tests/` | Model-independent unit and service/API tests |
| `outputs/` | Example event history, snapshots, and processed media |

## 10. Known Gaps, Discrepancies, and Deployment Risks

1. **Weight path drift:** `.env.example` names v3, `configs/default.yaml` names v4, and the edge profile plus some deployment/script examples name v1. Explicitly set the intended v4 `.pt` or v4 export for each environment.
2. **Alert-threshold drift:** `docs/ALERTS.md` and some comments describe older 8-of-10, 10-second, 0.50/0.70 thresholds. Current `default.yaml` is 2 of 8, 3 seconds, 0.47 suspected confidence, 1.15 growth, and 0.65 high-confidence confirmation with an additional 0.52 floor.
3. **Model-card version drift:** the model card is v1-oriented and its released-v1 training description differs from the notebook's clean v1 recipe. Treat each reported metric as tied to its source protocol.
4. **Incomplete per-class mAP50-95 artifacts:** aggregate values are recorded for some runs, but complete per-class mAP50-95 values are not in the model-card table or notebook comparison JSON. Do not fabricate missing values.
5. **Site validation gap:** the model card reports public internet sources and no MC200 site footage in training/evaluation. Night, rain, and IR are untested.
6. **RGB ambiguity:** water, oil, reflections, and dark wet surfaces remain difficult from one frame. Water class, frame-level heuristics, person suppression, and temporal logic are complementary defenses, not proof of correct classification.
7. **Static media exposure:** `/media/*` is mounted without API-key protection. Do not expose the service or output tree to untrusted networks without a reverse proxy/access policy.
8. **Permissive defaults:** API key is null and CORS is `["*"]` by default. Set an API key and restrict allowed origins for deployment.
9. **Retention:** events are bounded only in the in-memory API deque; the JSONL file and snapshot directory are not automatically rotated.
10. **Upload handling:** image bytes are read before size enforcement; set request-body limits at the ingress. Video jobs are serialized, stored in memory, and lost as job records on restart.
11. **Person filter limitations:** overlap uses bounding boxes, depends on COCO person detection, and is only invoked when the leak model returns candidates. It may suppress a true leak overlapping a worker or miss a person.
12. **No implemented water information alert or per-ROI thresholds:** these are noted as planned in `docs/ALERTS.md`, not present in the current API implementation.
13. **No cooldown timer:** alerts are deduplicated at track-level state transitions only. Faded/reappearing tracks can emit a new suspected event.
14. **TensorRT portability:** build and test engines on the deployment device and runtime version.
15. **Demo interpretation:** existing videos, snapshots, and JSONL events are evidence of example processing only; they are not a substitute for a documented acceptance test against the intended deployment environment.
