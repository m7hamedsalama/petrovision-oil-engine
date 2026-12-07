"""Optional MQTT publisher (pip install paho-mqtt). Topic default: petrovision/oil/{camera_id}/alerts"""

from __future__ import annotations

from app.core.config import MqttSettings
from app.core.logging import get_logger
from app.schemas.event import AlertEvent
from app.services.notifiers.base import Notifier

log = get_logger(__name__)


class MqttNotifier(Notifier):
    name = "mqtt"

    def __init__(self, settings: MqttSettings):
        import paho.mqtt.client as mqtt  # optional dependency

        self.settings = settings
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="petrovision-oil-engine")
        self._client.connect_async(settings.host, settings.port)
        self._client.loop_start()

    def send(self, event: AlertEvent) -> None:
        try:
            topic = self.settings.topic.format(camera_id=event.camera_id)
            self._client.publish(topic, event.model_dump_json(), qos=1)
        except Exception as exc:  # never break the camera loop
            log.error("MQTT publish failed: %s", exc)

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()
