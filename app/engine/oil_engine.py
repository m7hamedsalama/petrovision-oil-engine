"""
OilLeakEngine: the only place that talks to the segmentation model.

It loads the YOLO26-seg weights once (.pt, .onnx, .engine or an OpenVINO folder),
picks the device, and turns a BGR frame into a list of Detection objects.
Everything above this class (tracker, API, streams) never imports ultralytics.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.core.logging import get_logger
from app.engine.person_filter import PersonFilter
from app.engine.roi import RoiFilter
from app.engine.types import BBox, Detection

log = get_logger(__name__)


def polygon_area(points: np.ndarray | None) -> float:
    """Shoelace formula; no OpenCV needed."""
    if points is None or len(points) < 3:
        return 0.0
    x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class OilLeakEngine:
    def __init__(self, weights: Path, classes: Sequence[str], imgsz: int = 640,
                 conf: float = 0.35, device: str = "auto", half: bool = True,
                 min_area_px: float = 150.0, warmup: bool = True,
                 person_filter: PersonFilter | None = None):
        self.weights = Path(weights)
        self.classes = list(classes)
        self.imgsz = imgsz
        self.conf = conf
        self.device = resolve_device(device)
        self.half = bool(half) and self.device != "cpu"
        self.min_area_px = min_area_px
        self._model = None
        self._lock = threading.Lock()   # one GPU model shared by several camera threads
        self._warmup = warmup
        self.last_latency_ms: float = 0.0
        self.person_filter = person_filter
        if person_filter is not None:
            person_filter.device, person_filter.half = self.device, self.half
        self._local = threading.local()      # person boxes of the last frame, per camera thread

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> OilLeakEngine:
        if self._model is not None:
            return self
        if not self.weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self.weights}. "
                "Put the trained file there or set OIL_MODEL_WEIGHTS (see README, 'Model weights').")
        from ultralytics import YOLO  # imported here so the API and tests start without it

        t0 = time.perf_counter()
        self._model = YOLO(str(self.weights), task="segment")
        names = getattr(self._model, "names", None)
        if isinstance(names, dict) and names:
            model_classes = [names[i] for i in sorted(names)]
            if model_classes != self.classes:
                log.warning("Config classes %s differ from model classes %s; using the model's.",
                            self.classes, model_classes)
                self.classes = model_classes
        if self.person_filter is not None:
            self.person_filter.load()
        if self._warmup:
            self.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8))
        log.info("Model loaded: %s | device=%s half=%s | %.1fs", self.weights.name, self.device,
                 self.half, time.perf_counter() - t0)
        return self

    def info(self) -> dict:
        return {
            "weights": self.weights.name,
            "loaded": self.is_loaded,
            "classes": self.classes,
            "imgsz": self.imgsz,
            "candidate_conf": self.conf,
            "device": self.device,
            "half": self.half,
            "last_latency_ms": round(self.last_latency_ms, 2),
            "person_filter": self.person_filter is not None,
        }

    # ------------------------------------------------------------------ inference
    def predict(self, frame: np.ndarray, roi_filter: RoiFilter | None = None) -> list[Detection]:
        if self._model is None:
            self.load()
        t0 = time.perf_counter()
        with self._lock:
            kwargs = {"half": True} if self.half else {}
            result = self._model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                         verbose=False, **kwargs)[0]
            detections = self._to_detections(result, roi_filter)
            persons: list[BBox] = []
            if self.person_filter is not None:
                detections, persons = self.person_filter.filter(frame, detections)
        detections = self._filter_glare(frame, detections)
        self._local.person_boxes = persons
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return detections

    @property
    def last_person_boxes(self) -> list[BBox]:
        """Person boxes found on the last frame analysed by the calling thread (for drawing)."""
        return getattr(self._local, "person_boxes", [])

    def _to_detections(self, result, roi_filter: RoiFilter | None) -> list[Detection]:
        if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        detections: list[Detection] = []
        for box, conf, cls_id, poly in zip(boxes, confs, clss, result.masks.xy, strict=False):
            area = polygon_area(poly)
            if area < self.min_area_px:
                continue
            det = Detection(
                cls_name=self.classes[cls_id] if cls_id < len(self.classes) else str(cls_id),
                conf=float(conf), bbox=tuple(float(v) for v in box), area=area, polygon=poly)
            if roi_filter is not None:
                inside, asset = roi_filter.locate(det.center)
                if not inside:
                    continue
                det.asset_id = asset
            detections.append(det)
        return detections

    @staticmethod
    def _filter_glare(frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        import cv2
        h, w = frame.shape[:2]
        water_dets = [d for d in detections if d.cls_name == "water"]
        kept: list[Detection] = []
        for det in detections:
            if det.cls_name not in ("oil_leak", "pipe_leak"):
                kept.append(det)
                continue

            # ????? ?????? ??? ??? ???? water ?????? ??? ???? ????? ?? ????
            is_water_overlap = False
            for wd in water_dets:
                ix1, iy1 = max(det.bbox[0], wd.bbox[0]), max(det.bbox[1], wd.bbox[1])
                ix2, iy2 = min(det.bbox[2], wd.bbox[2]), min(det.bbox[3], wd.bbox[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_a = (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])
                area_b = (wd.bbox[2] - wd.bbox[0]) * (wd.bbox[3] - wd.bbox[1])
                iou = inter / max(area_a + area_b - inter, 1e-9)
                if iou >= 0.35 and wd.conf >= det.conf * 0.85:
                    is_water_overlap = True
                    break
            if is_water_overlap:
                continue

            x1 = max(0, int(det.bbox[0]))
            y1 = max(0, int(det.bbox[1]))
            x2 = min(w, int(det.bbox[2]))
            y2 = min(h, int(det.bbox[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            roi = frame[y1:y2, x1:x2]
            ring_pixels = np.empty((0, 3), dtype=np.uint8)
            if det.polygon is not None and len(det.polygon) >= 3:
                pad = 16
                rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
                rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
                ext_roi = frame[ry1:ry2, rx1:rx2]
                mask = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                pts = np.round(det.polygon - np.array([rx1, ry1])).astype(np.int32)
                cv2.fillPoly(mask, [pts], 255)
                pixels = ext_roi[mask == 255]
                dilated = cv2.dilate(mask, np.ones((15, 15), np.uint8), iterations=1)
                ring_pixels = ext_roi[(dilated == 255) & (mask == 0)]
            else:
                pixels = roi.reshape(-1, 3)
            if len(pixels) == 0:
                continue

            # ??? ?????? ????? ?????? ??????
            overexposed = np.mean(np.min(pixels, axis=1) > 215)
            if overexposed >= 0.35:
                continue

            # ??? ????? ??????? ????? ????? ??? (?? ??????? ??? ????? ??????????? ?????? ????????)
            gray_in = float(np.median(np.mean(pixels, axis=1)))
            if gray_in > 142.0 and len(ring_pixels) > 0:
                gray_out = float(np.median(np.mean(ring_pixels, axis=1)))
                amber_in = float(np.median(0.5 * (pixels[:, 2].astype(np.float32) + pixels[:, 1].astype(np.float32)) - pixels[:, 0].astype(np.float32)))
                amber_out = float(np.median(0.5 * (ring_pixels[:, 2].astype(np.float32) + ring_pixels[:, 1].astype(np.float32)) - ring_pixels[:, 0].astype(np.float32)))
                if gray_out > 120.0 and (gray_in / gray_out) > 0.83 and (amber_in - amber_out) < 10.0:
                    continue

            kept.append(det)
        return kept
