"""
PersonFilter: ignore leak masks that sit on a person.

The leak model was trained on floors, pipes and equipment and has never seen people, so
dark hair, skin or red clothes can look like an oil puddle. A small COCO detector
(YOLO26n, class 0 = person) finds people, and any leak instance whose box lies mostly
inside a (slightly enlarged) person box is dropped before it reaches the tracker.

Workers will walk in front of the cameras all day, so this filter stays on in production
even after the leak model is retrained with person images as negatives.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.core.logging import get_logger
from app.engine.types import BBox, Detection

log = get_logger(__name__)

PERSON_CLASS = 0  # COCO


def inside_fraction(box: BBox, region: BBox) -> float:
    """Share of `box` area that lies inside `region` (0..1)."""
    ix1, iy1 = max(box[0], region[0]), max(box[1], region[1])
    ix2, iy2 = min(box[2], region[2]), min(box[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return inter / area


def pad_box(box: BBox, pad: float, width: int, height: int) -> BBox:
    w, h = box[2] - box[0], box[3] - box[1]
    return (max(0.0, box[0] - pad * w), max(0.0, box[1] - pad * h),
            min(float(width), box[2] + pad * w), min(float(height), box[3] + pad * h))


def suppress_on_persons(detections: Sequence[Detection], person_boxes: Sequence[BBox],
                        max_inside: float) -> tuple[list[Detection], list[Detection]]:
    """Split detections into (kept, dropped). Pure function, unit-tested."""
    kept, dropped = [], []
    for det in detections:
        if any(inside_fraction(det.bbox, p) >= max_inside for p in person_boxes):
            dropped.append(det)
        else:
            kept.append(det)
    return kept, dropped


class PersonFilter:
    def __init__(self, weights: str = "yolo26n.pt", conf: float = 0.40, max_inside: float = 0.50,
                 pad: float = 0.05, imgsz: int = 640, device: str = "cpu", half: bool = False,
                 hold_seconds: float = 1.0):
        self.weights = weights
        self.conf = conf
        self.max_inside = max_inside
        self.pad = pad
        self.imgsz = imgsz
        self.device = device
        self.half = half
        self.hold_seconds = hold_seconds      # remember people briefly: the detector can miss a frame
        self._model = None
        self._memory = threading.local()      # per camera thread: [(time, boxes), ...]

    def load(self) -> PersonFilter:
        if self._model is None:
            from ultralytics import YOLO

            # A bare name such as "yolo26n.pt" is downloaded by Ultralytics on first use.
            self._model = YOLO(self.weights if Path(self.weights).exists() else Path(self.weights).name)
            log.info("Person filter loaded: %s (conf %.2f, drop if >= %.0f%% inside a person)",
                     self.weights, self.conf, self.max_inside * 100)
        return self

    def detect(self, frame: np.ndarray) -> list[BBox]:
        self.load()
        kwargs = {"half": True} if self.half else {}
        result = self._model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=[PERSON_CLASS],
                                     device=self.device, verbose=False, **kwargs)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        h, w = frame.shape[:2]
        return [pad_box(tuple(float(v) for v in b), self.pad, w, h) for b in result.boxes.xyxy.cpu().numpy()]

    def filter(self, frame: np.ndarray, detections: list[Detection]) -> tuple[list[Detection], list[BBox]]:
        """(kept detections, person boxes). Skips the person model when there is nothing to check."""
        if not detections:
            return detections, []
        persons = self._with_memory(self.detect(frame))
        kept, dropped = suppress_on_persons(detections, persons, self.max_inside)
        if dropped:
            log.debug("Person filter dropped %d of %d instances", len(dropped), len(detections))
        return kept, persons

    def _with_memory(self, persons: list[BBox], now: float | None = None) -> list[BBox]:
        """Current boxes plus the ones seen in the last hold_seconds (the detector flickers)."""
        now = time.monotonic() if now is None else now
        history = [(t, b) for t, b in getattr(self._memory, "history", []) if now - t <= self.hold_seconds]
        if persons:
            history.append((now, persons))
        self._memory.history = history
        merged = list(persons)
        for _, boxes in history:
            merged.extend(b for b in boxes if b not in merged)
        return merged
