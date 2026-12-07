"""One call per alert: save it, push it to live clients, forward it to the backend."""

from __future__ import annotations

from collections.abc import Iterable

from app.core.logging import get_logger
from app.schemas.event import AlertEvent
from app.services.event_bus import EventBus
from app.services.event_store import EventStore
from app.services.notifiers.base import Notifier

log = get_logger(__name__)


class AlertDispatcher:
    def __init__(self, store: EventStore, bus: EventBus, notifiers: Iterable[Notifier] = ()):
        self.store = store
        self.bus = bus
        self.notifiers: list[Notifier] = list(notifiers)

    def dispatch(self, event: AlertEvent, snapshot_jpeg: bytes | None = None) -> AlertEvent:
        event = self.store.save(event, snapshot_jpeg)
        log.warning("ALERT %-8s %-9s %s", event.severity.value.upper(), event.level.value, event.message)
        self.bus.publish(event)
        for notifier in self.notifiers:
            try:
                notifier.send(event)
            except Exception as exc:  # a broken channel must not stop the others
                log.error("%s notifier failed: %s", notifier.name, exc)
        return event

    def close(self) -> None:
        for notifier in self.notifiers:
            notifier.close()
