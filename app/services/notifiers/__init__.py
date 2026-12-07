"""Outbound alert channels (backend webhook, MQTT). Built from settings.notifiers."""

from __future__ import annotations

from app.core.config import NotifierSettings
from app.core.logging import get_logger
from app.services.notifiers.base import Notifier

log = get_logger(__name__)


def build_notifiers(settings: NotifierSettings) -> list[Notifier]:
    notifiers: list[Notifier] = []
    if settings.webhook.enabled and settings.webhook.url:
        from app.services.notifiers.webhook import WebhookNotifier

        notifiers.append(WebhookNotifier(settings.webhook))
        log.info("Webhook notifier -> %s", settings.webhook.url)
    if settings.mqtt.enabled:
        try:
            from app.services.notifiers.mqtt import MqttNotifier

            notifiers.append(MqttNotifier(settings.mqtt))
            log.info("MQTT notifier -> %s:%s", settings.mqtt.host, settings.mqtt.port)
        except ImportError:
            log.error("mqtt.enabled is true but paho-mqtt is not installed")
    return notifiers


__all__ = ["Notifier", "build_notifiers"]
