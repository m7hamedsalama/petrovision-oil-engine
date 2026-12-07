"""
POST every alert as JSON to the backend (e.g. http://backend:8000/api/alerts).

Runs in its own worker thread with a queue, so a slow or offline backend never slows
the camera loop. Retries with exponential back-off; uses only the standard library.
"""

from __future__ import annotations

import queue
import threading
import time
import urllib.error
import urllib.request

from app.core.config import WebhookSettings
from app.core.logging import get_logger
from app.schemas.event import AlertEvent
from app.services.notifiers.base import Notifier

log = get_logger(__name__)


class WebhookNotifier(Notifier):
    name = "webhook"

    def __init__(self, settings: WebhookSettings, max_queue: int = 500):
        if not settings.url:
            raise ValueError("webhook.url is empty")
        self.settings = settings
        self._queue: queue.Queue[AlertEvent | None] = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._worker, name="webhook", daemon=True)
        self._thread.start()

    def send(self, event: AlertEvent) -> None:
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            log.error("Webhook queue full, dropping event %s", event.event_id)

    def _post(self, body: bytes) -> int:
        headers = {"Content-Type": "application/json", "User-Agent": "petrovision-oil-engine"}
        if self.settings.api_key:
            headers["X-API-Key"] = self.settings.api_key
        req = urllib.request.Request(self.settings.url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.settings.timeout_s) as resp:  # noqa: S310
            return resp.status

    def _worker(self) -> None:
        while True:
            event = self._queue.get()
            if event is None:
                return
            body = event.model_dump_json().encode("utf-8")
            for attempt in range(1, self.settings.retries + 1):
                try:
                    status = self._post(body)
                    log.info("Webhook delivered %s (%s) -> HTTP %s", event.event_id, event.level.value, status)
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    log.warning("Webhook attempt %d/%d failed for %s: %s",
                                attempt, self.settings.retries, event.event_id, exc)
                    time.sleep(min(2 ** attempt, 30))
            else:
                log.error("Webhook gave up on %s", event.event_id)

    def close(self) -> None:
        self._queue.put(None)
