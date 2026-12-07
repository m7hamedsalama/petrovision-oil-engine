# PetroVision 360 - Oil Leak Engine

PetroVision 360 Oil Leak Engine is a production-oriented computer vision service for detecting and segmenting petroleum/hydraulic leaks, pipe drips, and water in live RGB camera streams or uploaded media. It exposes a FastAPI HTTP/WebSocket API and is designed for decision support: an alarm is emitted only after a candidate is tracked over time and confirmed by persistence and/or growth.

> This system does not replace pressure monitoring, gas detection, certified fire/leak instrumentation, or human inspection.

## Live Demo

### Processed demo videos

The following media is stored relative to this project directory.

#### Oil leak demo 1

<video src="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/oil_leak.mp4" poster="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/snapshots_oil_leak/oil_leak.jpg" controls preload="metadata" width="850"></video>

[Download/open oil_leak.mp4](outputs/processed/videos/oil_leak.mp4)

[![Preview oil_leak.mp4](outputs/processed/videos/snapshots_oil_leak/oil_leak.jpg)](outputs/processed/videos/oil_leak.mp4)

#### Oil leak demo 2

<video src="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/oil_leak2.mp4" poster="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/snapshots_oil_leak2/oil_leak.jpg" controls preload="metadata" width="850"></video>

[Download/open oil_leak2.mp4](outputs/processed/videos/oil_leak2.mp4)

[![Preview oil_leak2.mp4](outputs/processed/videos/snapshots_oil_leak2/oil_leak.jpg)](outputs/processed/videos/oil_leak2.mp4)

#### Oil leak demo 3

<video src="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/oil_leak3.mp4" poster="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/snapshots_oil_leak3/oil_leak.jpg" controls preload="metadata" width="850"></video>

[Download/open oil_leak3.mp4](outputs/processed/videos/oil_leak3.mp4)

[![Preview oil_leak3.mp4](outputs/processed/videos/snapshots_oil_leak3/oil_leak.jpg)](outputs/processed/videos/oil_leak3.mp4)

#### Water false-positive suppression demo

<video src="https://github.com/PetroVision-360/PetroVision-AI-engine/raw/refs/heads/main/petrovision-oil-engine/outputs/processed/videos/water_test.mp4" controls preload="metadata" width="850"></video>

[Download/open water_test.mp4](outputs/processed/videos/water_test.mp4)

## Table of contents

- [Live Demo](#live-demo)
- [Overview and key capabilities](#overview-and-key-capabilities)
- [System architecture](#system-architecture)
- [Project structure](#project-structure)
- [Model, training, dataset, and evaluation](#model-training-dataset-and-evaluation)
- [Installation and setup](#installation-and-setup)
- [Configuration](#configuration)
- [Running the service](#running-the-service)
- [API reference](#api-reference)
- [Testing](#testing)
- [Docker](#docker)
- [Demo results and visual showcase](#demo-results-and-visual-showcase)
- [Operations and limitations](#operations-and-limitations)
- [Documentation map](#documentation-map)

## Overview and key capabilities

- **Three-class instance segmentation:** `oil_leak`, `pipe_leak`, and `water`.
- **YOLO26s-seg:** real-time segment masks at a 640-pixel inference size. The production weight in this project is `oil_leak_seg_v4.pt`.
- **Water-aware suppression:** water is represented as an explicit class. The runtime also suppresses oil/pipe detections with high overlap to a strong water prediction, reducing puddle and reflection false alarms.
- **SAM 2.1 mask preparation:** source box annotations are converted to masks for segmentation training; boxes are retained when SAM coverage is below 10% of the source box.
- **Hard-negatives training:** human/background negatives and diverse oil-water scenes are used to reduce false detections on people, clothes, reflections, and unrelated backgrounds.
- **Person filtering:** a YOLO26n COCO person detector is run only when a leak candidate exists. Detection masks substantially inside a person/worker box are removed before tracking.
- **Temporal confirmation:** masks are matched into persistent tracks. Flicker, shadows, reflections, stable old stains, and short-lived detections are not immediately treated as leaks.
- **Stateful tracking:** track IDs persist across frames; a track can progress candidate -> suspected -> confirmed leak.
- **Alert fan-out:** one alert event is saved as a JSONL record and snapshot, emitted through WebSocket, and optionally posted to a webhook or published over MQTT.
- **Live and offline processing:** laptop/RTSP cameras and uploaded images/videos are supported. Uploaded video jobs use the same tracker and produce a processed MP4.
- **ROI support:** equipment polygons can tag detections with an asset ID and exclude detections outside configured equipment areas.

## System architecture

### Pipeline

```mermaid
flowchart LR
    A[Webcam / RTSP / uploaded media] --> B[Frame ingestion]
    B --> C[ROI filtering]
    C --> D[YOLO26s-seg prediction]
    D --> E[Mask area + glare filtering]
    E --> F[Person-filter suppression]
    F --> G[Stateful temporal tracker]
    G --> H{Level change?}
    H -->|No| I[Annotated preview]
    H -->|Suspected / Leak| J[Build AlertEvent]
    J --> K[Save snapshot + JSONL]
    J --> L[WebSocket / Webhook / MQTT]
    I --> M[REST MJPEG / processed video]
```

### Frame flow

1. **Ingestion:** `LatestFrameReader` reads webcam, RTSP, or video input in a separate thread and retains the newest frame rather than allowing inference latency to build a queue. The reader reconnects when an RTSP source drops.
2. **Inference:** `OilLeakEngine.predict()` runs YOLO26s-seg, converting masks and boxes into `Detection` objects. Tiny masks below `runtime.min_area_px` are discarded.
3. **Filtering:** configured polygon ROIs limit detections to equipment areas. A water-overlap check suppresses oil/pipe candidates that overlap an explicit water mask. Glare/overexposure and bright reflection checks reject additional visual false positives.
4. **Person suppression:** if leak candidates remain, the COCO person detector finds workers and pads its boxes. Detections whose bounding-box area is mostly inside a person region are removed. The person result is held briefly in thread-local memory to cover detector misses.
5. **Tracking:** `OilLeakTracker` performs greedy bounding-box/center matching and maintains hit history, confidence, area, class votes, duration, reference area, and level.
6. **Confirmation:** candidate persistence produces `suspected` (warning). A suspected track becomes `leak` (critical) after the configured duration and when its area grows or confidence is sufficiently high. Stable known/baseline stains remain ignored unless they grow.
7. **Alert publication:** level increases emit once per level change, not once per frame. `AlertDispatcher` saves the snapshot and JSONL event, publishes to WebSocket, and forwards to configured notifiers.
8. **Output:** live frames are encoded as JPEG/MJPEG previews; uploaded videos are processed at a configurable source-sampling rate and written to `outputs/processed/videos/`.

### Threading model

- One FastAPI/Uvicorn event loop handles HTTP and WebSocket traffic.
- One reader thread and one processing thread run per configured live camera.
- One model instance is shared by camera threads behind a lock; this prevents concurrent GPU inference.
- Uploaded videos run through one background worker with a job queue.
- Webhook delivery uses a dedicated notifier thread and isolated retries.

## Project structure

```text
petrovision-oil-engine/
├── app/
│   ├── main.py                 # FastAPI app and lifespan
│   ├── container.py            # application composition/dependency wiring
│   ├── core/
│   │   ├── config.py           # YAML/profile/.env typed configuration
│   │   └── logging.py          # logging setup
│   ├── engine/
│   │   ├── oil_engine.py       # YOLO26-seg wrapper and frame filtering
│   │   ├── person_filter.py    # YOLO26n person hard-negative suppression
│   │   ├── tracker.py          # persistence, growth, old stains, track matching
│   │   ├── roi.py              # equipment polygon filtering and asset tags
│   │   ├── rendering.py        # masks, tracks, banners, JPEG encoding
│   │   ├── video_source.py     # newest-frame reader and reconnect handling
│   │   └── types.py            # Detection and bounding-box types
│   ├── services/
│   │   ├── camera_pipeline.py  # live camera inference loop
│   │   ├── stream_manager.py   # start/stop/status of camera pipelines
│   │   ├── media_analyzer.py   # image and background video analysis
│   │   ├── alert_policy.py     # severity, colour, title, and message policy
│   │   ├── alert_dispatcher.py # snapshot/store/WebSocket/notifier fan-out
│   │   ├── event_store.py      # in-memory event index + events.jsonl
│   │   ├── event_bus.py        # WebSocket event pub/sub
│   │   └── notifiers/          # webhook and MQTT implementations
│   ├── api/
│   │   ├── deps.py             # API-key and model-ready dependencies
│   │   └── routes/             # health, detection, jobs, cameras, events, WS
│   ├── schemas/                # Pydantic API and AlertEvent contracts
│   └── models/weights/
│       ├── .gitkeep
│       └── oil_leak_seg_v4.pt # trained production checkpoint
├── configs/
│   ├── default.yaml            # base application/model/tracker settings
│   └── profiles/
│       ├── laptop.yaml         # laptop webcam profile
│       └── edge.yaml           # Jetson/MC200 RTSP/TensorRT profile
├── training/
│   ├── README.md
│   ├── notebooks/
│   │   └── petrovision-oil-engine.ipynb
│   └── data_review/
│       ├── ucf_decisions.py
│       ├── render_grids.py
│       ├── render_spotcheck.py
│       ├── apply_ucf_review.py
│       └── decisions.csv
├── scripts/
│   ├── run_live.py             # desktop live demo
│   ├── benchmark.py            # inference latency benchmark
│   ├── export_model.py         # TensorRT/ONNX/OpenVINO/TFLite export
│   ├── diagnose_frame.py       # detection/person-filter diagnosis
│   ├── capture_frames.py       # RTSP/webcam frame capture
│   └── send_test_alert.py      # webhook test event
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_alerts.py
│   ├── test_config.py
│   ├── test_person_filter.py
│   ├── test_roi.py
│   ├── test_services.py
│   └── test_tracker.py
├── docs/
│   ├── MODEL_CARD.md
│   ├── ARCHITECTURE.md
│   ├── API.md
│   ├── ALERTS.md
│   └── DEPLOYMENT.md
├── assets/                     # assets placeholder
├── test_videos/                # local test-media directory
├── outputs/
│   ├── events/events.jsonl     # append-only alert event log
│   ├── snapshots/              # live alerts: UUID.jpg
│   └── processed/
│       ├── images/             # uploaded-image annotations
│       └── videos/             # processed demos and video-job MP4s
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── README.md
```

## Model, training, dataset, and evaluation

### Training workflow

The Kaggle notebook `training/notebooks/petrovision-oil-engine.ipynb` documents an iterative, data-centric workflow:

1. Download eight Roboflow segmentation sources covering oil stains, pipe leaks, refinery puddles, and water.
2. Deduplicate augmented variants by original Roboflow/photo stem and/or MD5 metadata, so augmented copies do not cross data splits.
3. Re-map labels to the fixed three-class schema: `oil_leak`, `pipe_leak`, and `water`.
4. Convert box labels to instance masks with SAM 2.1 box prompts. A weak SAM conversion is replaced with the source box where SAM coverage is below 10%.
5. Split by original photo, 80/10/10 into train/validation/test.
6. Run clean baseline training, then UCF-specific label review, fine-tuning, hard-negative training, class rebalancing, and v4 domain expansion.

### Dataset sources and curation

Eight public Roboflow sources are listed in the model card:

- oil datasets: `tryout/oil-leak`, `gui-9ur92/oil-leaks-detection`, `oil-detection/oil-leak-detection`, `ucf-hbgtt/se-spill-data`, and `oil-spill-a0l20/oil-stain-detection`;
- pipe: `pipe-leak/pipe-leak-yshqq`;
- water: `computervision-naujm/puddle-segmentation-zwiab` and `projet-industrie/water-puddles-du0za`.

The reviewed UCF subset contained 129 original photos. The review kept 54 and removed 75 due to uncertain oil/water distinctions, oversized polygons, non-liquid surfaces, wet surfaces, tiny/far objects, or conflicting labels.

The model-card final review benchmark uses 5,766 train, 955 validation, and 381 test images. Confirm licences before redistribution.

### Hard negatives and iterative checkpoints

The training notebook reports the following progression:

| Stage | Change | Recorded result |
|---|---|---|
| Baseline | 100-epoch YOLO26s-seg baseline | Mask mAP50 0.745; UCF noise was identified as a major source of oil false alarms |
| v1 / clean | Manual UCF cleaning and 30-epoch fine-tune | Mask mAP50 0.778; oil 0.755; pipe 0.899; water 0.680 on the reviewed test set |
| v2 / negative | 800 COCO 2017 person/general-background hard negatives | Human false alarms reduced to 1/60 at 0.50; general-scene false alarms 0/20 |
| v3 | 3x oil oversampling, majority capping, cosine LR | Oil mask mAP50 0.804, all mask mAP50 0.790, and 0/80 false alarms |
| v4 | Additional diverse oil-spill domains and strong augmentations | Production checkpoint `oil_leak_seg_v4.pt`; 0/80 false alarms in the notebook negative benchmark |

The model card's final released-v1 test summary reports:

| Model | mAP50 all | mAP50-95 all | Oil | Pipe | Water |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.771 | 0.476 | 0.731 | 0.907 | 0.673 |
| Released v1 fine-tune | 0.778 | 0.480 | 0.755 | 0.899 | 0.680 |

At 640-pixel image-level evaluation for released v1:

- oil leak: 45/51 found, 0 false alarms;
- pipe leak: 102/104 found, 0 false alarms;
- water: 181/188 found, 1 false alarm.

Validation: mAP50 all 0.761; oil 0.693; pipe 0.858; water 0.733.

Test-time input-size measurements ranked 640 as the best operating size: 640 produced 0.667 oil mAP50/all 0.747 and 15.9 ms/image on a T4, versus lower scores or higher latency at 800/960/1280.

### Evaluation interpretation

The v4 checkpoint is intended to improve cross-domain production robustness compared with v1. Metrics from notebook iterations, the model card, and runtime demos should not be mixed as if they came from one identical test protocol. Public-internet training is not a substitute for site-specific validation, especially for the MC200 camera. Oil versus water in a single RGB frame remains visually ambiguous.

## Installation and setup

### Windows/Python

Requirements: Python 3.10-3.12 is recommended; Python 3.11 is the Docker base and CI runtime.

```powershell
cd petrovision-oil-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If pip is slow or the disk is constrained:

```powershell
$env:TEMP="D:\pytemp"
$env:TMP="D:\pytemp"
python -m pip install --timeout 120 --retries 10 --no-cache-dir -r requirements.txt
```

For development and tests:

```powershell
python -m pip install -r requirements-dev.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Model weight

Place the trained production weight here:

```text
app/models/weights/oil_leak_seg_v4.pt
```

The weight is already present in this project checkout. If `OIL_MODEL_WEIGHTS` is changed, it may point to `.pt`, `.onnx`, `.engine`, or an OpenVINO export. The service starts without a weight for API development, but model-dependent endpoints return HTTP 503 until the weight exists.

## Configuration

Configuration precedence is:

1. `configs/default.yaml`
2. `configs/profiles/<OIL_PROFILE>.yaml`
3. `.env` and process environment variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

### Key default settings

| Section/key | Default | Purpose |
|---|---|---|
| `app.host`, `app.port` | `0.0.0.0`, `8001` | API bind address and port |
| `model.weights` | `app/models/weights/oil_leak_seg_v4.pt` | segmentation checkpoint |
| `model.imgsz` | `640` | inference resolution |
| `model.candidate_conf` | `0.35` | deliberately low recall-oriented candidate threshold |
| `model.device`, `model.half` | `auto`, `true` | auto CPU/CUDA; FP16 only on GPU |
| `person_filter.enabled` | `true` | suppress leak masks on people |
| `person_filter.max_inside` | `0.50` | drop candidate if at least half is inside a person box |
| `person_filter.hold_seconds` | `1.0` | retain person boxes across short detector misses |
| `runtime.idle_fps`, `boost_fps` | `5`, `10` | quiet versus active-track processing rate |
| `runtime.video_fps` | `10` | uploaded-video sampling target |
| `runtime.min_area_px` | `150` | discard small mask polygons |
| `tracker.persist_window`, `persist_hits` | `8`, `2` | actual default hit history and persistence threshold |
| `tracker.suspect_conf` | `0.47` | mean confidence used for suspected state |
| `tracker.confirm_seconds` | `3` | suspected duration before confirmed state can occur |
| `tracker.growth_ratio` | `1.15` | 15% growth confirmation condition |
| `tracker.confirm_conf` | `0.65` | mean confidence alternative confirmation condition |
| `tracker.stain_seconds` | `1800` | stable-puddle old-stain timeout |
| `tracker.match_iou` | `0.10` | track matching IoU |
| `alerts` | amber warning/red critical | visual and event severity policy |
| `storage.outputs_dir` | `outputs` | snapshots, events, uploads, and processed media |

Although `.env.example` names `oil_leak_seg_v3.pt`, `configs/default.yaml` and this checkout use `oil_leak_seg_v4.pt`. Update `.env`/`OIL_MODEL_WEIGHTS` explicitly if the existing example value is selected.

### Environment variables

| Variable | Purpose |
|---|---|
| `OIL_PROFILE` | `default`, `laptop`, or `edge` |
| `OIL_HOST`, `OIL_PORT`, `OIL_LOG_LEVEL` | server bind and logging |
| `OIL_API_KEY` | protect `/api/v1/*` and `/ws/alerts` |
| `OIL_MODEL_WEIGHTS` | weight path or export |
| `OIL_MODEL_DEVICE` | `auto`, `cpu`, `0`, or another CUDA device |
| `OIL_CAMERA_SOURCE` | override the first camera source |
| `OIL_BACKEND_WEBHOOK_URL` | webhook URL; setting it enables the webhook |
| `OIL_BACKEND_API_KEY` | sent as `X-API-Key` to the webhook |
| `OIL_OUTPUTS_DIR` | output base directory |
| `OIL__SECTION__KEY=value` | generic nested override, for example `OIL__TRACKER__CONFIRM_SECONDS=15` |

Camera sources may be webcam index `0`, RTSP URL, or a video path. RTSP passwords should be kept only in `.env`, not committed.

## Running the service

### Local FastAPI/Uvicorn

```powershell
Copy-Item .env.example .env
# Set OIL_PROFILE=laptop and OIL_MODEL_WEIGHTS=app/models/weights/oil_leak_seg_v4.pt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

Or:

```powershell
.\.venv\Scripts\python.exe -m app.main
```

Open:

- Swagger: `http://localhost:8001/docs`
- ReDoc: `http://localhost:8001/redoc`
- Health: `http://localhost:8001/health`
- Laptop MJPEG: `http://localhost:8001/api/v1/cameras/cam-01/stream`

### Desktop demo without FastAPI

```powershell
.\.venv\Scripts\python.exe scripts\run_live.py
.\.venv\Scripts\python.exe scripts\run_live.py --source outputs\processed\videos\oil_leak.mp4
```

Press `q` to quit and `s` to save an annotated frame.

### API key

If `OIL_API_KEY` is set:

```bash
curl -H "X-API-Key: YOUR_KEY" http://localhost:8001/api/v1/model
```

Health is always public. WebSocket clients pass `?api_key=YOUR_KEY` or `X-API-Key`.

## API reference

All `/api/v1/*` routes require `OIL_API_KEY` when configured. `/health` is public. Static media is under `/media/*`.

### Health and model

#### `GET /health`

```json
{
  "status": "ok",
  "service": "PetroVision 360 - Oil Leak Engine",
  "version": "1.0.0",
  "profile": "laptop",
  "model_loaded": true,
  "cameras_running": 1
}
```

#### `GET /api/v1/model`

```json
{
  "weights": "oil_leak_seg_v4.pt",
  "loaded": true,
  "classes": ["oil_leak", "pipe_leak", "water"],
  "imgsz": 640,
  "candidate_conf": 0.35,
  "device": "cpu",
  "half": false,
  "last_latency_ms": 42.1,
  "person_filter": true,
  "leak_classes": ["oil_leak", "pipe_leak"]
}
```

### Image detection

#### `POST /api/v1/detect/image`

Multipart fields: `file` (JPG/JPEG/PNG/BMP/WebP) and optional `save_annotated=true`.

```bash
curl -F "file=@frame.jpg" -F "save_annotated=true" \
  http://localhost:8001/api/v1/detect/image
```

```json
{
  "image_id": "7f9d1b3d-...",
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
      "polygon": [[412.0, 620.0], [690.0, 701.0]]
    }
  ],
  "latency_ms": 42.1,
  "annotated_image_url": "/media/processed/images/7f9d1b3d-....jpg"
}
```

This endpoint performs only a single-frame prediction and does not create temporal tracks or alerts.

### Video jobs

#### `POST /api/v1/detect/video`

Multipart fields: `file` (MP4/AVI/MOV/MKV) and optional `publish_events=false`. When false, video-confirmed events are returned in the job result but are not written to the persistent event store or sent to external notifiers.

```bash
curl -F "file=@clip.mp4" -F "publish_events=false" \
  http://localhost:8001/api/v1/detect/video
```

Returns HTTP 202 with a `VideoJob` containing `job_id`, `status`, and `created_at`.

#### `GET /api/v1/jobs`

Returns all in-memory video jobs, newest first.

#### `GET /api/v1/jobs/{job_id}`

```json
{
  "job_id": "4db1fc18-...",
  "status": "done",
  "filename": "clip.mp4",
  "progress": 1.0,
  "result": {
    "frames_analysed": 200,
    "duration_s": 20.0,
    "analysed_fps": 10.0,
    "leak_confirmed": true,
    "max_level": "leak",
    "processed_video_url": "/media/processed/videos/4db1fc18-....mp4",
    "events": []
  }
}
```

### Cameras

- `GET /api/v1/cameras` - list configured cameras and status.
- `GET /api/v1/cameras/{camera_id}` - status for one camera.
- `POST /api/v1/cameras/{camera_id}/start` - optional JSON body `{"source":"rtsp://..."}`.
- `POST /api/v1/cameras/{camera_id}/stop` - stop the camera pipeline.
- `GET /api/v1/cameras/{camera_id}/frame` - latest JPEG; HTTP 404 before a frame exists.
- `GET /api/v1/cameras/{camera_id}/stream` - live MJPEG preview.

Start and preview example:

```bash
curl -X POST http://localhost:8001/api/v1/cameras/cam-01/start
curl -X POST http://localhost:8001/api/v1/cameras/cam-01/stop
```

A camera is not accessible from Docker Desktop on Windows; use RTSP or run natively.

### Events

- `GET /api/v1/events?camera_id=cam-01&severity=critical&limit=50&offset=0` - newest-first event history.
- `GET /api/v1/events/{event_id}` - one event.
- `GET /api/v1/events/{event_id}/snapshot` - JPEG snapshot.
- `GET /media/snapshots/{event_id}.jpg` - direct static snapshot URL.

`EventStore` appends schema 1.0 JSON objects to `outputs/events/events.jsonl` and keeps a bounded in-memory index.

### WebSocket

```text
ws://localhost:8001/ws/alerts
ws://localhost:8001/ws/alerts?camera_id=cam-01&api_key=YOUR_KEY
```

Every non-ping message is an `AlertEvent`. The server sends `{"type":"ping"}` every 30 seconds.

### AlertEvent

```json
{
  "schema_version": "1.0",
  "event_id": "3f6c1f0e-0b7a-4f53-9d6e-2c1a3f4b5d6e",
  "event_type": "oil_leak.alert",
  "source": "petrovision-oil-engine",
  "timestamp": "2026-12-03T18:30:12.512Z",
  "camera_id": "cam-01",
  "camera_name": "Laptop webcam",
  "asset_id": "pump-P101",
  "level": "leak",
  "level_code": 2,
  "severity": "critical",
  "color": "#D32F2F",
  "title": "Leak confirmed",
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

Use `event_id` as the webhook idempotency key; retries may deliver the same event more than once.

### HTTP errors

- `401` missing/invalid API key
- `404` camera/event/job not found
- `409` camera not running or stream unavailable
- `413` upload exceeds `storage.max_upload_mb`
- `415` unsupported image/video extension
- `422` unreadable image/video
- `503` model weights missing or model not loaded

## Testing

Tests use fake engines and in-memory/staged media, so the normal suite does not require a GPU or trained weight.

```powershell
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

Coverage includes:

- configuration merge/default/profile/environment behavior;
- health and model endpoints;
- image and video API jobs, wrong file types, API-key enforcement;
- camera/job/event routes;
- growing, flickering, stable, baseline-stain, water, and pipe tracking;
- person box padding and overlap suppression;
- person-memory handling across missed detections;
- ROI polygon behavior and asset tagging;
- JSONL persistence, alert policy, and notifier isolation;
- RTSP credential masking.

CI in `.github/workflows/ci.yml` installs `requirements-dev.txt`, runs `ruff check .`, and runs `pytest` on Python 3.11.

## Docker

The Docker image is a CPU Python 3.11 slim image. It mounts weights and outputs as volumes so model/output updates do not require rebuilding the application layer.

```powershell
Copy-Item .env.example .env
# Set OIL_PROFILE=default or laptop/edge and OIL_MODEL_WEIGHTS to the v4 weight
# Docker Desktop cannot access a Windows webcam; use RTSP or native execution
docker compose up --build -d
curl http://localhost:8001/health
```

Stop/remove:

```bash
docker compose down
```

The Compose file binds host port `8001` and mounts:

- `./app/models/weights` at `/app/app/models/weights:ro`
- `./outputs` at `/app/outputs`

For NVIDIA/Jetson deployment, build the TensorRT engine on the target device:

```bash
python scripts/export_model.py --format engine --weights app/models/weights/oil_leak_seg_v4.pt
python scripts/export_model.py --format engine --validate --data path/to/data.yaml
```

TensorRT engines are tied to the target GPU and TensorRT stack and are not portable across devices.

## Demo results and visual showcase

### Snapshot gallery: oil_leak

![oil_leak.jpg](outputs/processed/videos/snapshots_oil_leak/oil_leak.jpg)

![oil_leak1.jpg](outputs/processed/videos/snapshots_oil_leak/oil_leak1.jpg)

### Snapshot gallery: oil_leak2

![oil_leak.jpg](outputs/processed/videos/snapshots_oil_leak2/oil_leak.jpg)

![oil_leak2.jpg](outputs/processed/videos/snapshots_oil_leak2/oil_leak2.jpg)

![oil_leak3.jpg](outputs/processed/videos/snapshots_oil_leak2/oil_leak3.jpg)

![oil_leak4.jpg](outputs/processed/videos/snapshots_oil_leak2/oil_leak4.jpg)

![oil_leak5.jpg](outputs/processed/videos/snapshots_oil_leak2/oil_leak5.jpg)

![ol_leak1.jpg](outputs/processed/videos/snapshots_oil_leak2/ol_leak1.jpg)

### Snapshot gallery: oil_leak3

![oil_leak.jpg](outputs/processed/videos/snapshots_oil_leak3/oil_leak.jpg)

![oil_leak1.jpg](outputs/processed/videos/snapshots_oil_leak3/oil_leak1.jpg)

![oil_leak3.jpg](outputs/processed/videos/snapshots_oil_leak3/oil_leak3.jpg)

## Operations and limitations

- Capture site-specific data from the exact camera location and operating mode.
- Validate night, rain, glare, IR, shadows, reflections, equipment vibration, and oil/water ambiguity.
- Configure ROIs around pumps, valves, flanges, and critical assets.
- Configure known old stains with `baseline_boxes` and allow the tracker to detect new growth.
- Set `OIL_API_KEY` and restrict CORS origins before exposing the service.
- Mount `outputs/` on persistent storage with snapshot retention/rotation.
- Use the webhook `event_id` to de-duplicate retries.
- Use TensorRT FP16 by default; validate exported INT8 models before deployment.
- The latest public benchmark is not proof of performance on one site's MC200 camera.
- The water class suppresses false alarms but cannot resolve every oil-versus-water case from RGB alone.

## Documentation map

- Model details: `docs/MODEL_CARD.md`
- System architecture: `docs/ARCHITECTURE.md`
- API contract and backend integration: `docs/API.md`
- Alert states and thresholds: `docs/ALERTS.md`
- Laptop, Docker, Jetson, and MC200 deployment: `docs/DEPLOYMENT.md`
- Training reproduction: `training/README.md`
