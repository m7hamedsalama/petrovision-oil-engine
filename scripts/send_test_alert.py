"""
Send a fake AlertEvent to the backend webhook, so the backend team can build and test
their endpoint without a camera, a GPU or the model.

    python scripts/send_test_alert.py --url http://localhost:8000/api/alerts
    python scripts/send_test_alert.py --url http://localhost:8000/api/alerts --level suspected --api-key KEY
    python scripts/send_test_alert.py --print          # only print the JSON
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import CameraSettings, WebhookSettings, load_settings  # noqa: E402
from app.engine.tracker import LEVEL_LEAK, LEVEL_SUSPECTED  # noqa: E402
from app.services.alert_policy import build_alert  # noqa: E402
from app.services.notifiers.webhook import WebhookNotifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="backend endpoint (default: OIL_BACKEND_WEBHOOK_URL)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--level", choices=["suspected", "leak"], default="leak")
    ap.add_argument("--class-name", choices=["oil_leak", "pipe_leak"], default="oil_leak")
    ap.add_argument("--print", action="store_true", help="print the JSON and exit")
    args = ap.parse_args()

    settings = load_settings()
    raw = {
        "level": LEVEL_LEAK if args.level == "leak" else LEVEL_SUSPECTED,
        "class": args.class_name, "track_id": 1, "asset_id": "pump-P101",
        "area_px": 23110.0, "growth_ratio": 1.32, "mean_conf": 0.81,
        "bbox": [412.0, 530.5, 690.2, 701.0], "duration_s": 14.2, "ts": time.time(),
    }
    camera = CameraSettings(id="cam-test", name="Test camera")
    event = build_alert(raw, settings.alerts, camera, frame_shape=(720, 1280))
    event = event.model_copy(update={"snapshot_url": None})
    print(event.model_dump_json(indent=2))
    if args.print:
        return

    url = args.url or settings.notifiers.webhook.url
    if not url:
        raise SystemExit("No URL: pass --url or set OIL_BACKEND_WEBHOOK_URL")
    hook = WebhookNotifier(WebhookSettings(enabled=True, url=url, retries=1,
                                           api_key=args.api_key or settings.notifiers.webhook.api_key))
    status = hook._post(event.model_dump_json().encode("utf-8"))
    print(f"POST {url} -> HTTP {status}")


if __name__ == "__main__":
    main()
