"""Shared fixtures. Tests never need a GPU, the weights or ultralytics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import Settings, load_settings  # noqa: E402
from app.engine.types import Detection  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env={"OIL_OUTPUTS_DIR": str(tmp_path / "outputs")})


class FakeEngine:
    """Stands in for OilLeakEngine: returns one fixed oil puddle for every frame."""

    def __init__(self, detections=None):
        poly = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.float32)
        self.detections = detections if detections is not None else [
            Detection(cls_name="oil_leak", conf=0.9, bbox=(100, 100, 200, 200), area=10000.0, polygon=poly)]
        self.classes = ["oil_leak", "pipe_leak", "water"]
        self.last_latency_ms = 1.0
        self.is_loaded = True

    def load(self):
        return self

    def predict(self, frame, roi_filter=None):
        return list(self.detections)

    def info(self) -> dict:
        return {"weights": "fake.pt", "loaded": True, "classes": self.classes, "imgsz": 640,
                "candidate_conf": 0.35, "device": "cpu", "half": False, "last_latency_ms": 1.0}


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()
