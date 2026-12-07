"""Draw detections and tracks on a frame (preview window, MJPEG stream, snapshots, processed videos)."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from app.engine.roi import RoiFilter
from app.engine.tracker import LEVEL_LEAK, LEVEL_NAMES, LEVEL_STAIN, LEVEL_SUSPECTED, OilLeakTracker
from app.engine.types import Detection

Color = tuple[int, int, int]

LEVEL_COLORS: dict[int, Color] = {  # BGR
    LEVEL_STAIN: (160, 160, 160),
    0: (255, 200, 0),                 # candidate: cyan-blue
    LEVEL_SUSPECTED: (7, 193, 255),   # amber  (#FFC107)
    LEVEL_LEAK: (47, 47, 211),        # red    (#D32F2F)
}
CLASS_COLORS: dict[str, Color] = {
    "oil_leak": (47, 47, 211),
    "pipe_leak": (0, 140, 255),
    "water": (230, 180, 40),
}


def _poly(det: Detection | None) -> np.ndarray | None:
    if det is None or det.polygon is None or len(det.polygon) < 3:
        return None
    return det.polygon.astype(np.int32)


def _fill(frame: np.ndarray, poly: np.ndarray, color: Color, alpha: float = 0.35) -> None:
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _label(frame: np.ndarray, text: str, org: tuple[int, int], color: Color) -> None:
    x, y = org
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x, y - h - 6), (x + w + 6, y), color, -1)
    cv2.putText(frame, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def draw_rois(frame: np.ndarray, roi_filter: RoiFilter | None) -> None:
    if roi_filter is None:
        return
    for name, poly in roi_filter.rois:
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(frame, [pts], True, (120, 120, 120), 1)
        cv2.putText(frame, name, (int(pts[0][0]), int(pts[0][1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)


def draw_persons(frame: np.ndarray, boxes: Iterable[tuple[float, float, float, float]]) -> None:
    """Purple boxes: leak masks inside them are ignored."""
    color = (200, 60, 160)
    for x1, y1, x2, y2 in boxes:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        _label(frame, "person - ignored", (p1[0], max(20, p1[1] + 22)), color)


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Single-image view: colour by class, no temporal state."""
    for det in detections:
        color = CLASS_COLORS.get(det.cls_name, (255, 255, 255))
        poly = _poly(det)
        if poly is not None:
            _fill(frame, poly, color)
            cv2.polylines(frame, [poly], True, color, 2)
        x1, y1, _, _ = map(int, det.bbox)
        _label(frame, f"{det.cls_name} {det.conf:.2f}", (x1, max(20, y1)), color)
    return frame


def draw_tracks(frame: np.ndarray, tracker: OilLeakTracker, detections: Iterable[Detection],
                roi_filter: RoiFilter | None = None, fps: float | None = None,
                person_boxes: Iterable[tuple[float, float, float, float]] = (),
                debug: bool = False) -> np.ndarray:
    """Live view: colour by alert level (amber = suspected, red = leak).

    debug=False (default) draws only suspected / leak tracks. debug=True also shows the raw
    masks, candidates and the person boxes, to understand what the engine is doing.
    """
    draw_rois(frame, roi_filter)
    if debug:
        draw_persons(frame, person_boxes)
        for det in detections:
            poly = _poly(det)
            if poly is not None:
                cv2.polylines(frame, [poly], True, (255, 255, 255), 1)
    worst = LEVEL_STAIN
    for track in tracker.tracks.values():
        if track.level < LEVEL_SUSPECTED and (not debug or not (track.hits and track.hits[-1])):
            continue   # candidates / old stains are internal state, shown only in debug mode
        color = LEVEL_COLORS.get(track.level, (255, 255, 255))
        poly = _poly(track.last_detection)
        if poly is not None and track.level >= LEVEL_SUSPECTED:
            _fill(frame, poly, color)
        x1, y1, x2, y2 = map(int, track.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        _label(frame, f"#{track.track_id} {LEVEL_NAMES[track.level]} {track.mean_conf():.2f}",
               (x1, max(20, y1)), color)
        worst = max(worst, track.level)
    if worst >= LEVEL_SUSPECTED:
        banner = "LEAK CONFIRMED" if worst == LEVEL_LEAK else "SUSPECTED LEAK"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), LEVEL_COLORS[worst], -1)
        cv2.putText(frame, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if fps is not None:
        cv2.putText(frame, f"{fps:.1f} fps", (frame.shape[1] - 110, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()
