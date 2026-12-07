import json
import time

from app.core.config import CameraSettings
from app.engine.tracker import LEVEL_LEAK, LEVEL_SUSPECTED
from app.schemas.event import AlertEvent, Severity
from app.services.alert_dispatcher import AlertDispatcher
from app.services.alert_policy import build_alert
from app.services.camera_pipeline import mask_source
from app.services.event_bus import EventBus
from app.services.event_store import EventStore

CAM = CameraSettings(id="cam-01", name="Pump room")


def raw(level=LEVEL_LEAK, cls="oil_leak", asset="pump-P101"):
    return {"level": level, "class": cls, "track_id": 3, "asset_id": asset, "area_px": 5000.0,
            "growth_ratio": 1.3, "mean_conf": 0.8, "bbox": [1.0, 2.0, 3.0, 4.0], "duration_s": 12.0,
            "ts": time.time()}


def test_leak_is_critical_red(settings):
    ev = build_alert(raw(), settings.alerts, CAM, frame_shape=(720, 1280))
    assert ev.severity == Severity.critical and ev.color == "#D32F2F"
    assert ev.level.value == "leak" and ev.level_code == 2
    assert "pump-P101" in ev.message and ev.frame_size.width == 1280
    assert ev.snapshot_url == f"/media/snapshots/{ev.event_id}.jpg"


def test_suspected_is_warning_amber(settings):
    ev = build_alert(raw(level=LEVEL_SUSPECTED, cls="pipe_leak", asset=None), settings.alerts, CAM)
    assert ev.severity == Severity.warning and ev.color == "#FFC107"
    assert ev.detection.class_label == "Pipe leak / drip"
    assert " at " not in ev.message


def test_event_json_round_trip(settings):
    ev = build_alert(raw(), settings.alerts, CAM)
    again = AlertEvent.model_validate_json(ev.model_dump_json())
    assert again == ev
    assert json.loads(ev.model_dump_json())["schema_version"] == "1.0"


def test_store_persists_and_filters(settings):
    store = EventStore(settings.outputs_path)
    a = store.save(build_alert(raw(), settings.alerts, CAM), b"\xff\xd8jpeg")
    b = store.save(build_alert(raw(level=LEVEL_SUSPECTED), settings.alerts, CAM))
    assert store.snapshot_path(a.event_id) is not None
    assert b.snapshot_url is None                       # no image -> no URL
    total, items = store.list()
    assert total == 2 and items[0].event_id == b.event_id   # newest first
    assert store.list(severity=Severity.critical)[0] == 1
    reopened = EventStore(settings.outputs_path)        # reloads events.jsonl
    assert reopened.get(a.event_id) is not None


class RecordingNotifier:
    name = "recording"

    def __init__(self):
        self.sent = []

    def send(self, event):
        self.sent.append(event)

    def close(self):
        pass


class BrokenNotifier(RecordingNotifier):
    name = "broken"

    def send(self, event):
        raise RuntimeError("backend down")


def test_dispatcher_survives_a_broken_channel(settings):
    good = RecordingNotifier()
    dispatcher = AlertDispatcher(EventStore(settings.outputs_path), EventBus(), [BrokenNotifier(), good])
    dispatcher.dispatch(build_alert(raw(), settings.alerts, CAM), b"jpeg")
    assert len(good.sent) == 1


def test_rtsp_password_is_masked():
    assert mask_source("rtsp://admin:hunter2@192.168.1.50:554/stream1") == "rtsp://admin:***@192.168.1.50:554/stream1"
    assert mask_source("0") == "0"
