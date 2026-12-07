"""
AlertEvent: the public contract with the backend.

The same JSON is sent by the webhook, pushed on the WebSocket, published on MQTT,
written to outputs/events/events.jsonl and returned by GET /api/v1/events.
Bump SCHEMA_VERSION on any breaking change.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


class Severity(str, Enum):
    info = "info"
    warning = "warning"       # suspected leak  -> amber / yellow
    critical = "critical"     # confirmed leak  -> red, alarm


class AlertLevel(str, Enum):
    suspected = "suspected"
    leak = "leak"


class EventDetection(BaseModel):
    track_id: int
    class_name: str = Field(examples=["oil_leak"])
    class_label: str = Field(examples=["Oil leak"])
    confidence: float = Field(ge=0, le=1, description="Mean confidence over the recent frames")
    bbox: list[float] = Field(description="[x1, y1, x2, y2] in frame pixels")
    area_px: float
    growth_ratio: float = Field(description="Current area / area when it was first suspected")
    duration_s: float = Field(description="Seconds since the puddle was first seen")


class FrameSize(BaseModel):
    width: int
    height: int


class AlertEvent(BaseModel):
    schema_version: str = SCHEMA_VERSION
    event_id: str
    event_type: str = "oil_leak.alert"
    source: str = "petrovision-oil-engine"
    timestamp: datetime
    camera_id: str
    camera_name: str = ""
    asset_id: str | None = Field(default=None, description="ROI / equipment name, if ROIs are configured")
    level: AlertLevel
    level_code: int = Field(description="1 = suspected, 2 = leak")
    severity: Severity
    color: str = Field(examples=["#D32F2F"], description="Suggested UI colour")
    title: str
    message: str
    detection: EventDetection
    frame_size: FrameSize | None = None
    snapshot_url: str | None = Field(default=None, examples=["/media/snapshots/<event_id>.jpg"])

    model_config = {"json_schema_extra": {"example": {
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
        "title": "Leak confirmed",
        "message": "Oil leak at pump-P101 on cam-01: area x1.32 in 14 s (conf 0.81)",
        "detection": {"track_id": 4, "class_name": "oil_leak", "class_label": "Oil leak",
                      "confidence": 0.81, "bbox": [412.0, 530.5, 690.2, 701.0], "area_px": 23110.0,
                      "growth_ratio": 1.32, "duration_s": 14.2},
        "frame_size": {"width": 1280, "height": 720},
        "snapshot_url": "/media/snapshots/3f6c1f0e-0b7a-4f53-9d6e-2c1a3f4b5d6e.jpg",
    }}}


class EventList(BaseModel):
    total: int
    items: list[AlertEvent]
