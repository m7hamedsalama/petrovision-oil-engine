"""Schemas for single-image and video-file analysis."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.event import AlertEvent


class DetectionOut(BaseModel):
    class_name: str
    confidence: float
    bbox: list[float]
    area_px: float
    asset_id: str | None = None
    polygon: list[list[float]] | None = Field(default=None, description="Mask outline [[x, y], ...]")


class ImageAnalysis(BaseModel):
    image_id: str
    width: int
    height: int
    leak_found: bool = Field(description="True if any oil_leak / pipe_leak instance passed suspect_conf")
    detections: list[DetectionOut]
    latency_ms: float
    annotated_image_url: str | None = None


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class VideoAnalysis(BaseModel):
    frames_analysed: int
    duration_s: float
    analysed_fps: float
    leak_confirmed: bool
    max_level: str = Field(description="none | suspected | leak")
    events: list[AlertEvent]
    processed_video_url: str | None = None


class VideoJob(BaseModel):
    job_id: str
    status: JobStatus
    filename: str
    created_at: datetime
    finished_at: datetime | None = None
    progress: float = Field(default=0.0, ge=0, le=1)
    error: str | None = None
    result: VideoAnalysis | None = None
