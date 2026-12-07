"""Notifier interface: something that forwards an AlertEvent outside the engine."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.event import AlertEvent


class Notifier(ABC):
    name: str = "notifier"

    @abstractmethod
    def send(self, event: AlertEvent) -> None:
        """Must not block the camera loop for long and must never raise."""

    def close(self) -> None:  # noqa: B027 - optional hook, default does nothing
        return None
