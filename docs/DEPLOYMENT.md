# Deployment

## 1. Laptop (development)

See the README quick start. Use `OIL_PROFILE=laptop`: webcam `0`, starts with the server, lower fps for CPU.

## 2. Docker (any Linux / Windows server, CPU)

```bash
cp .env.example .env                  # set OIL_PROFILE=default and the backend URL
# put the weights in app/models/weights/oil_leak_seg_v1.pt
docker compose up --build -d
curl http://localhost:8001/health
```

Weights and outputs are mounted as volumes, so updating the model does not need a rebuild.
A webcam is not reachable from Docker Desktop on Windows: use an RTSP camera or run natively.

## 3. Edge device (NVIDIA Jetson) with the Mercusys MC200

1. Install JetPack, then the JetPack builds of PyTorch and OpenCV (not the pip ones).
2. `pip install ultralytics fastapi "uvicorn[standard]" python-multipart pyyaml`
3. Copy the project and `oil_leak_seg_v1.pt` to the device.
4. Build the TensorRT engine **on the device** (an engine only runs on the GPU / TensorRT version it was built on):
   ```bash
   python scripts/export_model.py --format engine           # FP16 -> app/models/weights/oil_leak_seg_v1.engine
   ```
5. Measure latency on real frames:
   ```bash
   python scripts/capture_frames.py --source "rtsp://USER:PASS@IP:554/stream1" --out outputs/captures/site --every 2 --max 100
   python scripts/benchmark.py --weights app/models/weights/oil_leak_seg_v1.engine --images outputs/captures/site
   ```
6. `.env`: `OIL_PROFILE=edge`, `OIL_CAMERA_SOURCE=rtsp://...`, `OIL_BACKEND_WEBHOOK_URL=...`, `OIL_API_KEY=...`
7. Run as a service (systemd):
   ```ini
   [Unit]
   Description=PetroVision Oil Leak Engine
   After=network-online.target

   [Service]
   WorkingDirectory=/opt/petrovision-oil-engine
   ExecStart=/opt/petrovision-oil-engine/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8001
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

### MC200 RTSP

The Mercusys MC200 must have RTSP enabled with a camera account in the Mercusys app (check your firmware).
Typical URL: `rtsp://USER:PASSWORD@<camera-ip>:554/stream1` (main) or `/stream2` (sub stream, lower resolution,
usually enough at 640 px input). Test it first with VLC (*Media > Open Network Stream*).

## Production checklist

- [ ] `OIL_API_KEY` set; `cors_origins` limited to the dashboard origin
- [ ] Camera password only in `.env` (the API masks it: `rtsp://user:***@...`)
- [ ] TensorRT FP16 engine built on the device, latency measured
- [ ] ROIs drawn around each pump / valve / flange; known old stains in `baseline_boxes`
- [ ] Webhook tested with `scripts/send_test_alert.py`
- [ ] `outputs/` on a disk with space; old snapshots rotated
