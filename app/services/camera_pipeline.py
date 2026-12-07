"""
CameraPipeline: one live camera = one thread.

    LatestFrameReader -> OilLeakEngine.predict (ROI filter) -> OilLeakTracker
        -> draw_tracks (preview) -> build_alert -> AlertDispatcher (store, WebSocket, backend)

Analyses idle_fps frames per second, boost_fps while something is being tracked.
"""

from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone

from app.core.config import CameraSettings, Settings
from app.core.logging import get_logger
from app.engine.oil_engine import OilLeakEngine
from app.engine.rendering import draw_tracks, encode_jpeg
from app.engine.roi import RoiFilter
from app.engine.tracker import LEVEL_NAMES, LEVEL_SUSPECTED, OilLeakTracker, TrackerConfig
from app.engine.video_source import LatestFrameReader
from app.schemas.camera import CameraState, CameraStatus
from app.services.alert_dispatcher import AlertDispatcher
from app.services.alert_policy import build_alert

log = get_logger(__name__)


def mask_source(source: str) -> str:
    """rtsp://user:secret@host -> rtsp://user:***@host"""
    return re.sub(r"(://[^:/@]+:)[^@]+@", r"\1***@", str(source))


class CameraPipeline:
    def __init__(self, camera: CameraSettings, settings: Settings, engine: OilLeakEngine,
                 dispatcher: AlertDispatcher, source: str | None = None):
        self.camera = camera
        self.settings = settings
        self.engine = engine
        self.dispatcher = dispatcher
        self.source = source or camera.source
        self.roi_filter = RoiFilter.from_settings(camera.rois)
        self.tracker = OilLeakTracker(TrackerConfig(**settings.tracker.model_dump()),
                                      baseline_boxes=camera.baseline_boxes, camera_id=camera.id)
        self.reader: LatestFrameReader | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_jpeg: bytes | None = None
        self._jpeg_lock = threading.Lock()
        # status
        self.state = CameraState.stopped
        self.error: str | None = None
        self.fps = 0.0
        self.frames_analysed = 0
        self.events_emitted = 0
        self.started_at: datetime | None = None
        self.last_event_at: datetime | None = None

    # ------------------------------------------------------------------ control
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self.state, self.error = CameraState.starting, None
        self.started_at = datetime.now(timezone.utc)
        self._thread = threading.Thread(target=self._run, name=f"camera-{self.camera.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self.reader is not None:
            self.reader.stop()
        if self.state not in (CameraState.error, CameraState.ended):
            self.state = CameraState.stopped

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        run = self.settings.runtime
        try:
            self.engine.load()
            self.reader = LatestFrameReader(self.source, self.camera.reconnect_seconds).start()
            last_ts = 0.0
            log.info("Camera %s started (source=%s)", self.camera.id, mask_source(self.source))
            while not self._stop.is_set():
                target_fps = run.boost_fps if self.tracker.has_active_candidates() else run.idle_fps
                frame, ts = self.reader.read()
                if frame is None or ts == last_ts:
                    if self.reader.ended:
                        self.state = CameraState.ended
                        break
                    if not self.reader.connected and self.frames_analysed:
                        self.state = CameraState.reconnecting
                    time.sleep(0.005)
                    continue
                if ts - last_ts < 1.0 / target_fps:
                    time.sleep(0.002)
                    continue
                last_ts = ts
                self._process(frame, ts)
        except Exception as exc:  # report the failure through the status endpoint
            log.exception("Camera %s crashed", self.camera.id)
            self.state, self.error = CameraState.error, str(exc)
        finally:
            if self.reader is not None:
                self.reader.stop()
            log.info("Camera %s stopped", self.camera.id)

    def _process(self, frame, ts: float) -> None:
        t0 = time.perf_counter()
        detections = self.engine.predict(frame, self.roi_filter)
        raw_events = self.tracker.update(detections, now=ts)
        dt = time.perf_counter() - t0
        inst = 1.0 / max(dt, 1e-6)
        self.fps = inst if not self.fps else 0.9 * self.fps + 0.1 * inst
        self.frames_analysed += 1
        self.state = CameraState.running

        vis = draw_tracks(frame, self.tracker, detections, self.roi_filter, fps=self.fps,
                          person_boxes=getattr(self.engine, "last_person_boxes", []),
                          debug=self.settings.runtime.show_debug)
        jpeg = encode_jpeg(vis, self.settings.runtime.jpeg_quality)
        with self._jpeg_lock:
            self._latest_jpeg = jpeg

        for raw in raw_events:
            event = build_alert(raw, self.settings.alerts, self.camera, frame_shape=frame.shape[:2])
            self.dispatcher.dispatch(event, jpeg)
            self.events_emitted += 1
            self.last_event_at = event.timestamp

    # ------------------------------------------------------------------ read-outs
    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_lock:
            return self._latest_jpeg

    def current_level(self) -> str:
        worst = max((t.level for t in self.tracker.tracks.values()), default=-99)
        return LEVEL_NAMES[worst] if worst >= LEVEL_SUSPECTED else "none"

    def status(self) -> CameraStatus:
        return CameraStatus(
            camera_id=self.camera.id, name=self.camera.name, source=mask_source(self.source),
            state=self.state, fps=round(self.fps, 2), latency_ms=round(self.engine.last_latency_ms, 2),
            frames_analysed=self.frames_analysed, active_tracks=len(self.tracker.tracks),
            current_level=self.current_level(), events_emitted=self.events_emitted,
            started_at=self.started_at, last_event_at=self.last_event_at, error=self.error)
