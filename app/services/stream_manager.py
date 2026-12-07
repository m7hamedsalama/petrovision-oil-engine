"""Start, stop and inspect the live camera pipelines defined in settings.cameras."""

from __future__ import annotations

import builtins
import threading

from app.core.config import Settings
from app.core.logging import get_logger
from app.engine.oil_engine import OilLeakEngine
from app.schemas.camera import CameraState, CameraStatus
from app.services.alert_dispatcher import AlertDispatcher
from app.services.camera_pipeline import CameraPipeline, mask_source

log = get_logger(__name__)


class CameraNotFound(KeyError):
    pass


class StreamManager:
    def __init__(self, settings: Settings, engine: OilLeakEngine, dispatcher: AlertDispatcher):
        self.settings = settings
        self.engine = engine
        self.dispatcher = dispatcher
        self._pipelines: dict[str, CameraPipeline] = {}
        self._lock = threading.Lock()

    def _camera(self, camera_id: str):
        camera = self.settings.camera(camera_id)
        if camera is None:
            raise CameraNotFound(camera_id)
        return camera

    def start(self, camera_id: str, source: str | None = None) -> CameraStatus:
        camera = self._camera(camera_id)
        with self._lock:
            current = self._pipelines.get(camera_id)
            if current is not None and current.is_running:
                if source is None or source == current.source:
                    return current.status()
                current.stop()
            pipeline = CameraPipeline(camera, self.settings, self.engine, self.dispatcher, source)
            self._pipelines[camera_id] = pipeline
            pipeline.start()
        return pipeline.status()

    def stop(self, camera_id: str) -> CameraStatus:
        camera = self._camera(camera_id)
        with self._lock:
            pipeline = self._pipelines.get(camera_id)
        if pipeline is None:
            return CameraStatus(camera_id=camera.id, name=camera.name, source=mask_source(camera.source),
                                state=CameraState.stopped)
        pipeline.stop()
        return pipeline.status()

    def status(self, camera_id: str) -> CameraStatus:
        camera = self._camera(camera_id)
        pipeline = self._pipelines.get(camera_id)
        if pipeline is None:
            return CameraStatus(camera_id=camera.id, name=camera.name, source=mask_source(camera.source),
                                state=CameraState.stopped)
        return pipeline.status()

    def list(self) -> builtins.list[CameraStatus]:
        return [self.status(c.id) for c in self.settings.cameras]

    def pipeline(self, camera_id: str) -> CameraPipeline | None:
        self._camera(camera_id)
        return self._pipelines.get(camera_id)

    @property
    def running_count(self) -> int:
        return sum(1 for p in self._pipelines.values() if p.is_running)

    def start_autostart(self) -> None:
        for camera in self.settings.cameras:
            if camera.autostart:
                log.info("Autostarting camera %s", camera.id)
                self.start(camera.id)

    def stop_all(self) -> None:
        for pipeline in list(self._pipelines.values()):
            pipeline.stop()
