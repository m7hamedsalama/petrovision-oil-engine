"""Builds every long-lived object once and wires them together (simple dependency injection)."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.core.logging import get_logger
from app.engine.oil_engine import OilLeakEngine
from app.engine.person_filter import PersonFilter
from app.services.alert_dispatcher import AlertDispatcher
from app.services.event_bus import EventBus
from app.services.event_store import EventStore
from app.services.media_analyzer import ImageAnalyzer, VideoJobManager
from app.services.notifiers import build_notifiers
from app.services.stream_manager import StreamManager

log = get_logger(__name__)


@dataclass
class ServiceContainer:
    settings: Settings
    engine: OilLeakEngine
    store: EventStore
    bus: EventBus
    dispatcher: AlertDispatcher
    streams: StreamManager
    images: ImageAnalyzer
    videos: VideoJobManager

    @classmethod
    def build(cls, settings: Settings, engine: OilLeakEngine | None = None) -> ServiceContainer:
        settings.outputs_path.mkdir(parents=True, exist_ok=True)
        pf = settings.person_filter
        local_weights = settings.resolve(pf.weights)
        person_filter = PersonFilter(
            weights=str(local_weights) if local_weights.exists() else pf.weights,
            conf=pf.conf, max_inside=pf.max_inside, pad=pf.pad, imgsz=settings.model.imgsz,
            hold_seconds=pf.hold_seconds,
        ) if pf.enabled else None
        engine = engine or OilLeakEngine(
            weights=settings.weights_path, classes=settings.model.classes, imgsz=settings.model.imgsz,
            conf=settings.model.candidate_conf, device=settings.model.device, half=settings.model.half,
            min_area_px=settings.runtime.min_area_px, warmup=settings.model.warmup,
            person_filter=person_filter)
        store = EventStore(settings.outputs_path, keep=settings.storage.keep_events)
        bus = EventBus()
        dispatcher = AlertDispatcher(store, bus, build_notifiers(settings.notifiers))
        return cls(
            settings=settings, engine=engine, store=store, bus=bus, dispatcher=dispatcher,
            streams=StreamManager(settings, engine, dispatcher),
            images=ImageAnalyzer(settings, engine),
            videos=VideoJobManager(settings, engine, dispatcher),
        )

    def startup(self) -> None:
        try:
            self.engine.load()
        except FileNotFoundError as exc:
            # Start anyway so the backend team can develop against the API without the weights.
            log.error("%s  -> detection endpoints will return 503 until the file exists.", exc)
            return
        self.streams.start_autostart()

    def shutdown(self) -> None:
        self.streams.stop_all()
        self.videos.shutdown()
        self.dispatcher.close()
