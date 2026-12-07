"""
Event persistence: snapshots on disk, an append-only JSONL log, and a bounded in-memory index
for fast API queries. The backend owns the real database; this is the engine's local record.
"""

from __future__ import annotations

import builtins
import threading
from collections import deque
from pathlib import Path

from app.core.logging import get_logger
from app.schemas.event import AlertEvent, Severity

log = get_logger(__name__)


class EventStore:
    def __init__(self, outputs_dir: Path, keep: int = 5000):
        self.events_dir = outputs_dir / "events"
        self.snapshots_dir = outputs_dir / "snapshots"
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.events_dir / "events.jsonl"
        self._events: deque[AlertEvent] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.log_path.is_file():
            return
        bad = 0
        with open(self.log_path, encoding="utf-8") as f:
            for line in f:
                try:
                    self._events.append(AlertEvent.model_validate_json(line))
                except Exception:  # an old or corrupt line must not stop the service
                    bad += 1
        if bad:
            log.warning("Skipped %d unreadable lines in %s", bad, self.log_path)

    # ------------------------------------------------------------------ write
    def save(self, event: AlertEvent, snapshot_jpeg: bytes | None = None) -> AlertEvent:
        if snapshot_jpeg:
            (self.snapshots_dir / f"{event.event_id}.jpg").write_bytes(snapshot_jpeg)
        else:
            event = event.model_copy(update={"snapshot_url": None})
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
            self._events.append(event)
        return event

    # ------------------------------------------------------------------ read
    def list(self, camera_id: str | None = None, severity: Severity | None = None,
             limit: int = 50, offset: int = 0) -> tuple[int, builtins.list[AlertEvent]]:
        with self._lock:
            items = list(reversed(self._events))  # newest first
        if camera_id:
            items = [e for e in items if e.camera_id == camera_id]
        if severity:
            items = [e for e in items if e.severity == severity]
        return len(items), items[offset: offset + limit]

    def get(self, event_id: str) -> AlertEvent | None:
        with self._lock:
            return next((e for e in self._events if e.event_id == event_id), None)

    def snapshot_path(self, event_id: str) -> Path | None:
        path = self.snapshots_dir / f"{event_id}.jpg"
        return path if path.is_file() else None
