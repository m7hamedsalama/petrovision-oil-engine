"""Camera reader that always hands out the newest frame (no lag build-up on slow devices)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.logging import get_logger

log = get_logger(__name__)


def parse_source(source: str) -> int | str:
    """'0' -> webcam 0, anything else (RTSP URL, file path) stays a string."""
    source = str(source).strip()
    return int(source) if source.isdigit() else source


class LatestFrameReader:
    def __init__(self, source: str, reconnect_seconds: float = 3.0, realtime_files: bool = True):
        self.source = parse_source(source)
        self.reconnect_seconds = reconnect_seconds
        self.is_file = isinstance(self.source, str) and Path(self.source).is_file()
        self.realtime_files = realtime_files
        self.ended = False
        self.connected = False
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._cap: cv2.VideoCapture | None = None
        self._thread = threading.Thread(target=self._loop, name=f"reader-{source}", daemon=True)

    def start(self) -> LatestFrameReader:
        self._thread.start()
        return self

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        self.connected = cap.isOpened()
        if not self.connected:
            log.warning("Cannot open source %s", self.source)
        return cap

    def _loop(self) -> None:
        self._cap = self._open()
        file_fps = (self._cap.get(cv2.CAP_PROP_FPS) or 25.0) if self.is_file else None
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok:
                if self.is_file:
                    self.ended = True
                    break
                self.connected = False
                log.warning("Stream %s lost, retrying in %.0fs", self.source, self.reconnect_seconds)
                self._stop.wait(self.reconnect_seconds)
                if self._cap is not None:
                    self._cap.release()
                self._cap = self._open()
                continue
            self.connected = True
            with self._lock:
                self._frame, self._ts = frame, time.time()
            if file_fps and self.realtime_files:
                time.sleep(1.0 / file_fps)
        if self._cap is not None:
            self._cap.release()

    def read(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None, 0.0) if self._frame is None else (self._frame.copy(), self._ts)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
