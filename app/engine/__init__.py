"""Computer-vision core: model wrapper, temporal tracker, ROI filter, drawing, video input."""

from app.engine.tracker import (
                                LEVEL_CANDIDATE,
                                LEVEL_LEAK,
                                LEVEL_NAMES,
                                LEVEL_STAIN,
                                LEVEL_SUSPECTED,
                                OilLeakTracker,
                                TrackerConfig,
)
from app.engine.types import Detection

__all__ = [
    "Detection", "OilLeakTracker", "TrackerConfig",
    "LEVEL_STAIN", "LEVEL_CANDIDATE", "LEVEL_SUSPECTED", "LEVEL_LEAK", "LEVEL_NAMES",
]
