# API reference

Base URL: `http://<engine-host>:8001` - interactive docs: `/docs` (Swagger) and `/redoc`.

If `OIL_API_KEY` is set, every `/api/v1/*` call needs the header `X-API-Key: <key>`
(WebSocket: `?api_key=<key>` or the same header). `/health` is always open.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness: service, version, profile, model loaded, cameras running |
| GET | `/api/v1/model` | Weights, classes, device, latency |
| POST | `/api/v1/detect/image` | One image -> masks (no temporal logic) + annotated image URL |
| POST | `/api/v1/detect/video` | Video file -> background job (202) with the full temporal logic |
| GET | `/api/v1/jobs` | All video jobs |
| GET | `/api/v1/jobs/{job_id}` | Job status / result (`queued`, `running`, `done`, `failed`) |
| GET | `/api/v1/cameras` | Configured cameras and live status |
| GET | `/api/v1/cameras/{id}` | One camera: state, fps, latency, current level |
| POST | `/api/v1/cameras/{id}/start` | Start live detection (optional body `{"source": "rtsp://..."}`) |
| POST | `/api/v1/cameras/{id}/stop` | Stop it |
| GET | `/api/v1/cameras/{id}/frame` | Latest annotated frame (JPEG) |
| GET | `/api/v1/cameras/{id}/stream` | Live annotated MJPEG (use as `<img src>`) |
| GET | `/api/v1/events` | Alert history, newest first (`camera_id`, `severity`, `limit`, `offset`) |
| GET | `/api/v1/events/{event_id}` | One alert |
| GET | `/api/v1/events/{event_id}/snapshot` | Its snapshot (JPEG) |
| WS | `/ws/alerts` | Live alerts (`?camera_id=cam-01` to filter) |
| GET | `/media/...` | Static files: snapshots, annotated images, processed videos |

Errors use FastAPI's format `{"detail": "..."}` with 401 (API key), 404, 409 (camera not running),
413 (file too large), 415 (file type), 422 (unreadable media), 503 (weights missing).

## AlertEvent (schema_version 1.0)

The **same JSON** is POSTed to the backend webhook, sent on the WebSocket, published on MQTT and returned by
`/api/v1/events`.

```json
{
  "schema_version": "1.0",
  "event_id": "3f6c1f0e-0b7a-4f53-9d6e-2c1a3f4b5d6e",
  "event_type": "oil_leak.alert",
  "source": "petrovision-oil-engine",
  "timestamp": "2026-12-03T18:30:12.512000Z",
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

| Field | Notes |
|---|---|
| `event_id` | UUID, unique. Use it as the idempotency key: the webhook retries, so the backend may receive the same event twice. |
| `level` / `level_code` | `suspected` (1) or `leak` (2). |
| `severity` | `warning` or `critical`. Drive the UI from this field. |
| `asset_id` | ROI name, or `null` when no ROIs are configured. |
| `detection.track_id` | Same puddle = same track id: a `suspected` and a later `leak` event share it. |
| `snapshot_url` | Relative to the engine: `http://<engine-host>:8001` + `snapshot_url`. |

## Backend integration options

### 1. Webhook (recommended)

Set in the engine's `.env`:

```
OIL_BACKEND_WEBHOOK_URL=http://backend:8000/api/alerts
OIL_BACKEND_API_KEY=<key the backend expects>     # sent as X-API-Key
```

The engine POSTs each AlertEvent with `Content-Type: application/json`, timeout 5 s, 3 retries with back-off.
Any 2xx is success. Minimal FastAPI receiver on the backend side:

```python
from fastapi import FastAPI, Header

app = FastAPI()

@app.post("/api/alerts")
async def receive_alert(event: dict, x_api_key: str | None = Header(default=None)):
    # check x_api_key, upsert by event["event_id"], notify the dashboard
    return {"ok": True}
```

Test it without a camera or GPU:

```
python scripts/send_test_alert.py --url http://localhost:8000/api/alerts
```

### 2. WebSocket (dashboard or backend subscribes)

```js
const ws = new WebSocket("ws://ENGINE_HOST:8001/ws/alerts?camera_id=cam-01");
ws.onmessage = (msg) => {
  const data = JSON.parse(msg.data);
  if (data.type === "ping") return;          // keep-alive every 30 s
  showAlert(data);                            // AlertEvent
};
```

### 3. MQTT

`OIL__NOTIFIERS__MQTT__ENABLED=true`, topic `petrovision/oil/{camera_id}/alerts`, QoS 1, needs `paho-mqtt`.

## Examples

```bash
# image
curl -F "file=@frame.jpg" http://localhost:8001/api/v1/detect/image

# video (returns a job id)
curl -F "file=@clip.mp4" -F "publish_events=false" http://localhost:8001/api/v1/detect/video
curl http://localhost:8001/api/v1/jobs/<job_id>

# live camera
curl -X POST http://localhost:8001/api/v1/cameras/cam-01/start
#   open http://localhost:8001/api/v1/cameras/cam-01/stream in a browser
curl -X POST http://localhost:8001/api/v1/cameras/cam-01/stop
```
