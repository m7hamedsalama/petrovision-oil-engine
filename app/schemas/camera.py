"""Schemas for live camera pipelines."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class CameraState(str, Enum):
    stopped = "stopped"
    starting = "starting"
    running = "running"
    reconnecting = "reconnecting"
    ended = "ended"          # a video file reached its end
    error = "error"


class CameraStatus(BaseModel):
    camera_id: str
    name: str = ""
    source: str = Field(description="Masked: RTSP passwords are never returned")
    state: CameraState
    fps: float = 0.0
    latency_ms: float = 0.0
    frames_analysed: int = 0
    active_tracks: int = 0
    current_level: str = Field(default="none", description="Worst level on screen: none | suspected | leak")
    events_emitted: int = 0
    started_at: datetime | None = None
    last_event_at: datetime | None = None
    error: str | None = None


class CameraList(BaseModel):
    items: list[CameraStatus]


class CameraStartRequest(BaseModel):
    source: str | None = Field(default=None,
                               description="Override the configured source (webcam index, RTSP URL, file)")
