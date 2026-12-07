"""Pydantic models of everything the API sends or receives."""

from app.schemas.camera import CameraList, CameraStartRequest, CameraState, CameraStatus
from app.schemas.detection import DetectionOut, ImageAnalysis, JobStatus, VideoAnalysis, VideoJob
from app.schemas.event import SCHEMA_VERSION, AlertEvent, AlertLevel, EventDetection, EventList, Severity
from app.schemas.system import Health, ModelInfo

__all__ = [
    "AlertEvent", "AlertLevel", "EventDetection", "EventList", "Severity", "SCHEMA_VERSION",
    "DetectionOut", "ImageAnalysis", "JobStatus", "VideoAnalysis", "VideoJob",
    "CameraList", "CameraStartRequest", "CameraState", "CameraStatus",
    "Health", "ModelInfo",
]
