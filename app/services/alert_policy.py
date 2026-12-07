"""Turn a raw tracker event into the public AlertEvent (severity, colour, human message)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.core.config import AlertSettings, CameraSettings
from app.engine.tracker import LEVEL_LEAK, LEVEL_SUSPECTED
from app.schemas.event import AlertEvent, AlertLevel, EventDetection, FrameSize, Severity

_LEVELS = {LEVEL_SUSPECTED: AlertLevel.suspected, LEVEL_LEAK: AlertLevel.leak}


def build_alert(raw: dict, alerts: AlertSettings, camera: CameraSettings,
                frame_shape: tuple[int, int] | None = None,
                timestamp: datetime | None = None) -> AlertEvent:
    level = _LEVELS[raw["level"]]
    style = alerts.levels[level.value]
    cls = raw["class"]
    label = alerts.class_labels.get(cls, cls.replace("_", " ").capitalize())
    where = f" at {raw['asset_id']}" if raw.get("asset_id") else ""
    if level == AlertLevel.leak:
        message = (f"{label}{where} on {camera.id}: area x{raw['growth_ratio']:.2f} "
                   f"in {raw['duration_s']:.0f} s (conf {raw['mean_conf']:.2f})")
    else:
        message = (f"Possible {label.lower()}{where} on {camera.id}, watching it "
                   f"(conf {raw['mean_conf']:.2f})")

    event_id = str(uuid.uuid4())
    ts = timestamp or datetime.fromtimestamp(raw.get("ts", 0) or datetime.now().timestamp(), tz=timezone.utc)
    return AlertEvent(
        event_id=event_id,
        timestamp=ts,
        camera_id=camera.id,
        camera_name=camera.name,
        asset_id=raw.get("asset_id"),
        level=level,
        level_code=raw["level"],
        severity=Severity(style.severity),
        color=style.color,
        title=f"{style.title}: {label}",
        message=message,
        detection=EventDetection(
            track_id=raw["track_id"], class_name=cls, class_label=label,
            confidence=raw["mean_conf"], bbox=raw["bbox"], area_px=raw["area_px"],
            growth_ratio=raw["growth_ratio"], duration_s=raw["duration_s"]),
        frame_size=FrameSize(width=frame_shape[1], height=frame_shape[0]) if frame_shape else None,
        snapshot_url=f"/media/snapshots/{event_id}.jpg",
    )
