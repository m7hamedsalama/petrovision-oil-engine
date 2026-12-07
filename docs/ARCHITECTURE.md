# Architecture

## Layers

```mermaid
flowchart LR
    subgraph Input
        CAM[RGB camera<br/>webcam / MC200 RTSP]
        UP[Uploaded image / video]
    end

    subgraph Engine["app/engine (computer vision, no web code)"]
        VS[LatestFrameReader<br/>video_source.py]
        M[OilLeakEngine<br/>YOLO26s-seg<br/>oil_engine.py]
        ROI[RoiFilter<br/>roi.py]
        TR[OilLeakTracker<br/>persistence + growth<br/>tracker.py]
        R[Rendering<br/>rendering.py]
    end

    subgraph Services["app/services (use cases)"]
        CP[CameraPipeline<br/>1 thread per camera]
        SM[StreamManager]
        MA[ImageAnalyzer /<br/>VideoJobManager]
        AP[alert_policy<br/>level -> severity, colour]
        AD[AlertDispatcher]
        ES[(EventStore<br/>events.jsonl + snapshots)]
        EB[EventBus]
        NT[Notifiers<br/>webhook / MQTT]
    end

    subgraph API["app/api (FastAPI)"]
        REST[REST /api/v1]
        WS[WebSocket /ws/alerts]
        MJ[MJPEG /cameras/id/stream]
    end

    BE[Backend]
    UI[Dashboard]

    CAM --> VS --> CP
    UP --> REST --> MA
    CP --> M
    MA --> M
    M --> ROI --> TR
    CP --> TR
    MA --> TR
    TR --> AP --> AD
    CP --> R --> MJ
    AD --> ES
    AD --> EB --> WS
    AD --> NT --> BE
    SM --> CP
    REST --> SM
    REST --> ES
    WS --> UI
    MJ --> UI
    BE --> UI
```

| Layer | Folder | Rule |
|---|---|---|
| Core | `app/core` | Settings (typed, YAML + env) and logging. No business logic. |
| Engine | `app/engine` | Pure computer vision. Knows nothing about HTTP. `ultralytics` is imported only in `oil_engine.py`. |
| Services | `app/services` | Use cases: live cameras, uploaded media, alert building, storage, delivery. |
| Schemas | `app/schemas` | Pydantic models = the contract with the backend. |
| API | `app/api` | Thin FastAPI routes: validate input, call a service, return a schema. |
| Composition | `app/container.py` | Builds every object once and wires them (dependency injection). |

The tracker, alert policy, storage and API are tested without a GPU or the weights (`tests/`, fake model).

## Live camera loop (`CameraPipeline`)

1. `LatestFrameReader` reads the stream in its own thread and keeps **only the newest frame**,
   so a slow model never builds up delay. It reconnects by itself if RTSP drops.
2. The loop analyses **5 fps** when the scene is quiet and **10 fps** while a candidate is tracked
   (`runtime.idle_fps` / `boost_fps`).
3. `OilLeakEngine.predict` returns instance masks (`oil_leak`, `pipe_leak`, `water`) above
   `candidate_conf = 0.35`; blobs under 150 px are dropped; if ROIs are set, only puddles inside an
   equipment ROI are kept and tagged with its `asset_id`.
   The **person filter** (YOLO26n COCO, runs only when there is a leak candidate) drops any mask whose box is
   >= 50 % inside a person: the leak model was trained without people, and hair / skin / red clothes can look
   like oil.
4. `OilLeakTracker` matches masks to tracks over time and decides the level (see `docs/ALERTS.md`).
5. A level **increase** produces one alert: `build_alert` adds severity, colour and a message;
   `AlertDispatcher` saves the snapshot and the event, pushes it to WebSocket clients and forwards it
   to the backend. Each channel is isolated: a backend that is down never stops the camera.
6. The annotated frame is kept as JPEG for `/frame` and the MJPEG `/stream`.

## Threads

| Thread | Count | Work |
|---|---|---|
| uvicorn event loop | 1 | HTTP, WebSocket, MJPEG |
| `reader-*` | 1 per camera | read frames |
| `camera-*` | 1 per camera | inference + tracking + alerts |
| `video-job` | 1 | uploaded videos, one at a time |
| `webhook` | 1 | POST alerts with retries |

One model instance is shared by all cameras behind a lock (one GPU).

## Why vision-only, and why temporal logic

The project uses a regular RGB camera, no thermal camera and no extra sensors. A single frame cannot
tell oil from water, a shadow or an old stain reliably, so the model is tuned for recall
(`candidate_conf = 0.35`) and the tracker removes false alarms by asking: *does it stay, and does it grow?*
