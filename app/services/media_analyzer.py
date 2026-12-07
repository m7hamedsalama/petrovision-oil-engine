"""
Offline analysis of uploaded media.

* Images: one forward pass, no temporal logic -> detections + annotated image.
* Videos: the same tracker as the live cameras, run on video time -> alert events
  + an annotated copy of the video. Runs as a background job (see VideoJobManager).
"""

from __future__ import annotations

import builtins
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.config import CameraSettings, Settings
from app.core.logging import get_logger
from app.engine.oil_engine import OilLeakEngine
from app.engine.rendering import draw_detections, draw_tracks, encode_jpeg
from app.engine.tracker import LEVEL_LEAK, LEVEL_NAMES, OilLeakTracker, TrackerConfig
from app.schemas.detection import DetectionOut, ImageAnalysis, JobStatus, VideoAnalysis, VideoJob
from app.schemas.event import AlertEvent
from app.services.alert_dispatcher import AlertDispatcher
from app.services.alert_policy import build_alert

log = get_logger(__name__)


class InvalidMedia(ValueError):
    pass


class ImageAnalyzer:
    def __init__(self, settings: Settings, engine: OilLeakEngine):
        self.settings = settings
        self.engine = engine
        self.out_dir = settings.outputs_path / "processed" / "images"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, data: bytes, save_annotated: bool = True) -> ImageAnalysis:
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidMedia("Not a readable image (use JPG or PNG)")
        detections = self.engine.predict(frame)
        leak_classes = set(self.settings.tracker.leak_classes)
        image_id = str(uuid.uuid4())
        url = None
        if save_annotated:
            vis = draw_detections(frame.copy(), detections)
            (self.out_dir / f"{image_id}.jpg").write_bytes(encode_jpeg(vis, self.settings.runtime.jpeg_quality))
            url = f"/media/processed/images/{image_id}.jpg"
        return ImageAnalysis(
            image_id=image_id, width=frame.shape[1], height=frame.shape[0],
            leak_found=any(d.cls_name in leak_classes and d.conf >= self.settings.tracker.suspect_conf
                           for d in detections),
            detections=[DetectionOut(**d.to_dict()) for d in detections],
            latency_ms=round(self.engine.last_latency_ms, 2), annotated_image_url=url)


class VideoJobManager:
    """Runs one video at a time in the background; jobs are kept in memory."""

    def __init__(self, settings: Settings, engine: OilLeakEngine, dispatcher: AlertDispatcher):
        self.settings = settings
        self.engine = engine
        self.dispatcher = dispatcher
        self.upload_dir = settings.outputs_path / "uploads"
        self.out_dir = settings.outputs_path / "processed" / "videos"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, VideoJob] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-job")

    # ------------------------------------------------------------------ API
    def new_upload_path(self, suffix: str) -> tuple[str, Path]:
        job_id = str(uuid.uuid4())
        return job_id, self.upload_dir / f"{job_id}{suffix.lower() or '.mp4'}"

    def submit(self, job_id: str, path: Path, filename: str, publish: bool = False) -> VideoJob:
        job = VideoJob(job_id=job_id, status=JobStatus.queued, filename=filename,
                       created_at=datetime.now(timezone.utc))
        with self._lock:
            self._jobs[job_id] = job
        self._pool.submit(self._run, job_id, path, publish)
        return job

    def get(self, job_id: str) -> VideoJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> builtins.list[VideoJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ worker
    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].model_copy(update=fields)

    def _run(self, job_id: str, path: Path, publish: bool) -> None:
        self._update(job_id, status=JobStatus.running)
        try:
            result = self._analyze_video(job_id, path, publish)
            self._update(job_id, status=JobStatus.done, progress=1.0, result=result,
                         finished_at=datetime.now(timezone.utc))
        except Exception as exc:
            log.exception("Video job %s failed", job_id)
            self._update(job_id, status=JobStatus.failed, error=str(exc), finished_at=datetime.now(timezone.utc))
        finally:
            path.unlink(missing_ok=True)   # keep only the processed output

    @staticmethod
    def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
        for codec in ("avc1", "mp4v"):    # avc1 (H.264) plays in browsers; mp4v is the fallback
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
            if writer.isOpened():
                return writer
        raise RuntimeError("No video codec available for writing MP4")

    def _analyze_video(self, job_id: str, path: Path, publish: bool) -> VideoAnalysis:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise InvalidMedia("Not a readable video file")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(src_fps / self.settings.runtime.video_fps))
        out_fps = src_fps / step

        job = self.get(job_id)
        camera = CameraSettings(id=f"upload-{job_id[:8]}", name=job.filename if job else "upload")
        tracker = OilLeakTracker(TrackerConfig(**self.settings.tracker.model_dump()), camera_id=camera.id)
        started = datetime.now(timezone.utc)
        snap_dir = self.out_dir / f"{job_id}_snapshots"
        out_path = self.out_dir / f"{job_id}.mp4"
        writer = None
        events: list[AlertEvent] = []
        index = analysed = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if (index - 1) % step:
                    continue
                video_t = (index - 1) / src_fps
                detections = self.engine.predict(frame)
                raw_events = tracker.update(detections, now=video_t)
                vis = draw_tracks(frame, tracker, detections,
                                  person_boxes=getattr(self.engine, "last_person_boxes", []),
                                  debug=self.settings.runtime.show_debug)
                if writer is None:
                    writer = self._open_writer(out_path, out_fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
                analysed += 1
                for raw in raw_events:
                    event = build_alert(raw, self.settings.alerts, camera, frame_shape=frame.shape[:2],
                                        timestamp=started + timedelta(seconds=video_t))
                    jpeg = encode_jpeg(vis, self.settings.runtime.jpeg_quality)
                    if publish:
                        event = self.dispatcher.dispatch(event, jpeg)
                    else:
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        (snap_dir / f"{event.event_id}.jpg").write_bytes(jpeg)
                        event = event.model_copy(update={
                            "snapshot_url": f"/media/processed/videos/{snap_dir.name}/{event.event_id}.jpg"})
                    events.append(event)
                if total and analysed % 10 == 0:
                    self._update(job_id, progress=min(0.99, index / total))
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        max_code = max((e.level_code for e in events), default=0)
        return VideoAnalysis(
            frames_analysed=analysed, duration_s=round(index / src_fps, 2), analysed_fps=round(out_fps, 2),
            leak_confirmed=max_code >= LEVEL_LEAK,
            max_level=LEVEL_NAMES[max_code] if max_code else "none",
            events=events,
            processed_video_url=f"/media/processed/videos/{out_path.name}" if writer is not None else None)
