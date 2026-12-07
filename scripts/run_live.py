"""
Live demo in a desktop window, without the API (same engine, tracker and alerts as the server).

    python scripts/run_live.py                         # first camera in the config (webcam 0)
    python scripts/run_live.py --source path/to/video.mp4
    python scripts/run_live.py --source "rtsp://USER:PASS@IP:554/stream1" --profile edge

Keys: q = quit, s = save the current frame to outputs/captures/.
Alerts are saved to outputs/events/ and forwarded to the backend if a webhook is configured.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.container import ServiceContainer  # noqa: E402
from app.core.config import load_settings  # noqa: E402
from app.core.logging import get_logger, setup_logging  # noqa: E402
from app.services.camera_pipeline import CameraPipeline  # noqa: E402

log = get_logger("run_live")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None, help="config profile (laptop | edge)")
    ap.add_argument("--camera", default=None, help="camera id from the config (default: the first one)")
    ap.add_argument("--source", default=None, help="override the camera source")
    ap.add_argument("--weights", default=None, help="override model.weights")
    args = ap.parse_args()

    settings = load_settings(profile=args.profile)
    if args.weights:
        settings.model.weights = args.weights
    setup_logging(settings.app.log_level)
    if not settings.cameras:
        raise SystemExit("No camera in the config")
    camera = settings.camera(args.camera) if args.camera else settings.cameras[0]
    if camera is None:
        raise SystemExit(f"Camera '{args.camera}' not found in the config")

    try:
        cv2.namedWindow("probe", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("probe")
    except cv2.error:
        raise SystemExit(
            "This OpenCV build has no window support (opencv-python-headless is installed).\n"
            "Fix: pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python\n"
            "Or use the API preview: uvicorn app.main:app, then open /api/v1/cameras/cam-01/stream") from None

    container = ServiceContainer.build(settings)
    container.engine.load()
    pipeline = CameraPipeline(camera, settings, container.engine, container.dispatcher, args.source)
    pipeline.start()
    captures = settings.outputs_path / "captures"
    title = f"PetroVision 360 - Oil Leak ({camera.id})"
    log.info("Press q to quit, s to save a frame")
    try:
        while pipeline.is_running:
            jpeg = pipeline.latest_jpeg()
            if jpeg is not None:
                frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                cv2.imshow(title, frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and jpeg is not None:
                captures.mkdir(parents=True, exist_ok=True)
                path = captures / f"{camera.id}_{int(time.time() * 1000)}.jpg"
                path.write_bytes(jpeg)
                log.info("Saved %s", path)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        container.shutdown()
        cv2.destroyAllWindows()
        status = pipeline.status()
        log.info("Analysed %d frames, %d alerts, last state %s", status.frames_analysed,
                 status.events_emitted, status.state.value)


if __name__ == "__main__":
    main()
