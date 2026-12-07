"""
Temporal logic for oil-leak detection (vision only).

The model looks at one frame at a time. A real leak is an event that lasts and
usually grows, while most false alarms (shadows, reflections, people walking,
water that dries) flicker or stay the same size. This module turns per-frame
detections into tracked puddles with an alert level:

    0  candidate  - seen once or twice, no alert
    1  suspected  - seen in most of the recent frames with decent confidence
    2  leak       - suspected for long enough AND growing (or very confident)
    -1 old stain  - stable puddle (or known from the baseline), ignored unless it grows again

Pure Python, no model code here, so it can be unit-tested on any PC.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import median

from app.engine.types import Detection

LEVEL_STAIN = -1
LEVEL_CANDIDATE = 0
LEVEL_SUSPECTED = 1
LEVEL_LEAK = 2

LEVEL_NAMES = {
    LEVEL_STAIN: "old_stain",
    LEVEL_CANDIDATE: "candidate",
    LEVEL_SUSPECTED: "suspected",
    LEVEL_LEAK: "leak",
}


@dataclass
class TrackerConfig:
    leak_classes: tuple[str, ...] = ("oil_leak", "pipe_leak")
    stain_classes: tuple[str, ...] = ("old_stain",)
    persist_window: int = 10        # look at the last N processed frames
    persist_hits: int = 8           # need >= this many hits in the window for "suspected"
    suspect_conf: float = 0.50      # mean confidence of hits for "suspected"
    confirm_seconds: float = 10.0   # how long "suspected" must last before "leak"
    growth_ratio: float = 1.15      # area / reference area to count as growing
    confirm_conf: float = 0.70      # or this mean confidence confirms without growth
    stain_seconds: float = 1800.0   # stable this long -> old stain
    stable_tolerance: float = 0.05  # +-5% area change counts as stable
    match_iou: float = 0.20         # bbox IoU to match a detection to a track
    max_miss_seconds: float = 5.0   # drop a track not seen for this long
    baseline_iou: float = 0.50      # overlap with a known stain from the baseline


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _inside(point: tuple[float, float], box: Sequence[float], pad: float = 0.0) -> bool:
    x, y = point
    return box[0] - pad <= x <= box[2] + pad and box[1] - pad <= y <= box[3] + pad


@dataclass
class Track:
    track_id: int
    first_seen: float
    last_seen: float
    bbox: tuple[float, float, float, float]
    asset_id: str | None = None
    level: int = LEVEL_CANDIDATE
    max_level_emitted: int = LEVEL_CANDIDATE - 1
    suspected_since: float | None = None
    reference_area: float | None = None    # area when it first became suspected (or baseline area)
    stable_since: float | None = None
    stable_area: float | None = None
    from_baseline: bool = False
    hits: deque[bool] = field(default_factory=deque)
    confs: deque[float] = field(default_factory=deque)
    areas: deque[float] = field(default_factory=deque)
    class_votes: dict[str, int] = field(default_factory=dict)
    last_detection: Detection | None = None

    # -------- derived values --------
    def hit_count(self) -> int:
        return sum(self.hits)

    def mean_conf(self) -> float:
        return sum(self.confs) / len(self.confs) if self.confs else 0.0

    def smooth_area(self) -> float:
        return median(self.areas) if self.areas else 0.0

    def growth(self) -> float:
        if not self.reference_area:
            return 1.0
        return self.smooth_area() / max(self.reference_area, 1.0)

    def main_class(self) -> str:
        return max(self.class_votes, key=self.class_votes.get) if self.class_votes else "unknown"

    def to_event(self, camera_id: str) -> dict:
        """Raw tracker event; app.services.alert_policy turns it into the public AlertEvent."""
        x1, y1, x2, y2 = self.bbox
        return {
            "level": self.level,
            "level_name": LEVEL_NAMES[self.level],
            "camera_id": camera_id,
            "track_id": self.track_id,
            "asset_id": self.asset_id,
            "class": self.main_class(),
            "area_px": round(self.smooth_area(), 1),
            "growth_ratio": round(self.growth(), 3),
            "mean_conf": round(self.mean_conf(), 3),
            "bbox": [round(v, 1) for v in (x1, y1, x2, y2)],
            "first_seen": self.first_seen,
            "duration_s": round(self.last_seen - self.first_seen, 2),
        }


class OilLeakTracker:
    """Feed it the detections of every processed frame; it returns new alert events."""

    def __init__(self, config: TrackerConfig | None = None,
                 baseline_boxes: list[Sequence[float]] | None = None,
                 camera_id: str = "cam-01"):
        self.cfg = config or TrackerConfig()
        self.cfg.leak_classes = tuple(self.cfg.leak_classes)
        self.cfg.stain_classes = tuple(self.cfg.stain_classes)
        self.camera_id = camera_id
        self.baseline_boxes = [tuple(b) for b in (baseline_boxes or [])]
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    # ------------------------------------------------------------------
    def update(self, detections: list[Detection], now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        cfg = self.cfg
        relevant = [d for d in detections
                    if d.cls_name in cfg.leak_classes or d.cls_name in cfg.stain_classes]

        matched_tracks, used = self._match(relevant)

        # update matched / unmatched tracks
        for tid, track in list(self.tracks.items()):
            det = matched_tracks.get(tid)
            self._push(track, det, now)
            if now - track.last_seen > cfg.max_miss_seconds:
                del self.tracks[tid]

        # new tracks for unmatched detections
        for i, det in enumerate(relevant):
            if i in used:
                continue
            track = Track(track_id=self._next_id, first_seen=now, last_seen=now,
                          bbox=det.bbox, asset_id=det.asset_id)
            self._next_id += 1
            if any(bbox_iou(det.bbox, b) >= cfg.baseline_iou for b in self.baseline_boxes):
                track.from_baseline = True
                track.level = LEVEL_STAIN
                track.reference_area = det.area
                track.stable_area = det.area
            self._push(track, det, now)
            self.tracks[track.track_id] = track

        events = []
        for track in self.tracks.values():
            self._update_level(track, now)
            if track.level >= LEVEL_SUSPECTED and track.level > track.max_level_emitted:
                track.max_level_emitted = track.level
                ev = track.to_event(self.camera_id)
                ev["ts"] = now
                events.append(ev)
        return events

    def has_active_candidates(self) -> bool:
        """True while something is being watched; used to raise the frame rate."""
        return any(t.level >= LEVEL_CANDIDATE for t in self.tracks.values())

    # ------------------------------------------------------------------
    def _match(self, dets: list[Detection]):
        """Greedy matching by bbox IoU, with a centre-inside fallback (puddles change shape)."""
        pairs = []
        for tid, track in self.tracks.items():
            for i, det in enumerate(dets):
                iou = bbox_iou(track.bbox, det.bbox)
                if iou < self.cfg.match_iou:
                    w = track.bbox[2] - track.bbox[0]
                    if _inside(det.center, track.bbox, pad=0.25 * w):
                        iou = self.cfg.match_iou  # weakest acceptable match
                    else:
                        continue
                pairs.append((iou, tid, i))
        pairs.sort(reverse=True)
        matched, used_tracks, used_dets = {}, set(), set()
        for _iou, tid, i in pairs:
            if tid in used_tracks or i in used_dets:
                continue
            matched[tid] = dets[i]
            used_tracks.add(tid)
            used_dets.add(i)
        return matched, used_dets

    def _push(self, track: Track, det: Detection | None, now: float) -> None:
        w = self.cfg.persist_window
        track.hits.append(det is not None)
        while len(track.hits) > w:
            track.hits.popleft()
        if det is None:
            return
        track.last_seen = now
        track.bbox = det.bbox
        track.last_detection = det
        track.asset_id = det.asset_id or track.asset_id
        track.confs.append(det.conf)
        track.areas.append(det.area)
        while len(track.confs) > w:
            track.confs.popleft()
        while len(track.areas) > 5:
            track.areas.popleft()
        track.class_votes[det.cls_name] = track.class_votes.get(det.cls_name, 0) + 1

    def _update_level(self, track: Track, now: float) -> None:
        cfg = self.cfg
        area = track.smooth_area()

        # ---- stability bookkeeping (for old-stain detection) ----
        if track.stable_area is None or area <= 0:
            track.stable_area, track.stable_since = area, now
        elif abs(area / max(track.stable_area, 1.0) - 1.0) > cfg.stable_tolerance:
            track.stable_area, track.stable_since = area, now

        # ---- known / stable stain: stay ignored unless it grows ----
        if track.level == LEVEL_STAIN:
            if track.reference_area and area / max(track.reference_area, 1.0) >= cfg.growth_ratio:
                track.level = LEVEL_SUSPECTED        # an old stain that starts growing = new leak
                track.suspected_since = now
                track.level = LEVEL_SUSPECTED        # an old stain that starts growing = new leak
                track.suspected_since = now
                track.max_level_emitted = LEVEL_CANDIDATE - 1
            return

        main = track.main_class()
        if main in cfg.stain_classes:
            track.level = LEVEL_STAIN
            track.reference_area = area
            return

        if (track.stable_since is not None and now - track.stable_since >= cfg.stain_seconds
                and track.level < LEVEL_LEAK):
            track.level = LEVEL_STAIN
            track.reference_area = area
            return

        persistent = (track.hit_count() >= cfg.persist_hits
                      and track.mean_conf() >= cfg.suspect_conf)

        if track.level == LEVEL_CANDIDATE:
            if persistent:
                track.level = LEVEL_SUSPECTED
                track.suspected_since = now
                track.reference_area = area
            return

        if track.level == LEVEL_SUSPECTED:
            if track.hit_count() < max(1, cfg.persist_hits // 2):
                # it faded away (shadow moved, water dried): back to candidate
                track.level = LEVEL_CANDIDATE
                track.suspected_since = None
                track.max_level_emitted = min(track.max_level_emitted, LEVEL_CANDIDATE)
                return
            long_enough = now - (track.suspected_since or now) >= cfg.confirm_seconds
            growing = track.growth() >= cfg.growth_ratio
            very_sure = track.mean_conf() >= cfg.confirm_conf
            if long_enough and track.mean_conf() >= 0.52 and (growing or very_sure):
                track.level = LEVEL_LEAK
