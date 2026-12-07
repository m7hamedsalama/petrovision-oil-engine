"""Health and model-info schemas."""

from __future__ import annotations

from pydantic import BaseModel


class Health(BaseModel):
    status: str
    service: str
    version: str
    profile: str
    model_loaded: bool
    cameras_running: int


class ModelInfo(BaseModel):
    weights: str
    loaded: bool
    classes: list[str]
    leak_classes: list[str]
    imgsz: int
    candidate_conf: float
    device: str
    half: bool
    last_latency_ms: float
    person_filter: bool = False
