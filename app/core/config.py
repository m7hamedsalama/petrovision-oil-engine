"""
Application settings.

Load order (later wins):
    1. configs/default.yaml
    2. configs/profiles/<profile>.yaml      (profile = OIL_PROFILE, e.g. "laptop" or "edge")
    3. .env file and environment variables  (OIL_* named variables, then OIL__SECTION__KEY overrides)

Every value has a type, so a typo in a YAML file fails at start-up instead of at 3 a.m.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


# --------------------------------------------------------------------------- sections
class AppSettings(BaseModel):
    name: str = "PetroVision 360 - Oil Leak Engine"
    version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8001
    log_level: str = "INFO"
    api_key: str | None = None            # if set, every /api/v1 call needs header X-API-Key
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class ModelSettings(BaseModel):
    weights: str = "app/models/weights/oil_leak_seg_v1.pt"
    imgsz: int = 640
    candidate_conf: float = 0.35             # low on purpose: the temporal logic removes the noise
    device: str = "auto"                     # auto | cpu | 0 | cuda:0
    half: bool = True                        # FP16, only on a GPU
    classes: list[str] = Field(default_factory=lambda: ["oil_leak", "pipe_leak", "water"])
    warmup: bool = True


class PersonFilterSettings(BaseModel):
    enabled: bool = True
    weights: str = "yolo26n.pt"              # COCO detector; downloaded by Ultralytics on first use
    conf: float = 0.40
    max_inside: float = 0.50                 # drop a leak mask if >= 50 % of its box is inside a person
    pad: float = 0.05                        # enlarge person boxes by 5 % per side
    hold_seconds: float = 1.0                # keep a person box this long if the detector misses a frame


class RuntimeSettings(BaseModel):
    idle_fps: float = 5.0                    # frames analysed per second when nothing is tracked
    boost_fps: float = 10.0                  # while a candidate is being tracked
    video_fps: float = 5.0                   # sampling rate for uploaded video files
    min_area_px: float = 150.0               # ignore tiny blobs
    jpeg_quality: int = 85
    preview_fps: float = 10.0                # MJPEG preview rate
    show_debug: bool = False                 # False: draw only suspected / leak. True: also candidates, persons


class TrackerSettings(BaseModel):
    leak_classes: list[str] = Field(default_factory=lambda: ["oil_leak", "pipe_leak"])
    stain_classes: list[str] = Field(default_factory=lambda: ["old_stain"])
    persist_window: int = 10
    persist_hits: int = 8
    suspect_conf: float = 0.50
    confirm_seconds: float = 10.0
    growth_ratio: float = 1.15
    confirm_conf: float = 0.70
    stain_seconds: float = 1800.0
    stable_tolerance: float = 0.05
    match_iou: float = 0.20
    max_miss_seconds: float = 5.0
    baseline_iou: float = 0.50


class AlertLevelStyle(BaseModel):
    severity: str
    color: str                               # hex, for the dashboard
    title: str


class AlertSettings(BaseModel):
    levels: dict[str, AlertLevelStyle] = Field(default_factory=lambda: {
        "suspected": AlertLevelStyle(severity="warning", color="#FFC107", title="Suspected leak"),
        "leak": AlertLevelStyle(severity="critical", color="#D32F2F", title="Leak confirmed"),
    })
    class_labels: dict[str, str] = Field(default_factory=lambda: {
        "oil_leak": "Oil leak", "pipe_leak": "Pipe leak / drip", "water": "Water",
    })


class StorageSettings(BaseModel):
    outputs_dir: str = "outputs"
    max_upload_mb: int = 200
    keep_events: int = 5000                  # events kept in memory for the API


class WebhookSettings(BaseModel):
    enabled: bool = False
    url: str | None = None                # e.g. http://backend:8000/api/alerts
    api_key: str | None = None            # sent as X-API-Key
    timeout_s: float = 5.0
    retries: int = 3


class MqttSettings(BaseModel):
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 1883
    topic: str = "petrovision/oil/{camera_id}/alerts"


class NotifierSettings(BaseModel):
    webhook: WebhookSettings = Field(default_factory=WebhookSettings)
    mqtt: MqttSettings = Field(default_factory=MqttSettings)


class RoiSettings(BaseModel):
    name: str
    polygon: list[tuple[float, float]]


class CameraSettings(BaseModel):
    id: str
    name: str = ""
    source: str = "0"                        # webcam index, RTSP URL or video file
    autostart: bool = False
    reconnect_seconds: float = 3.0
    rois: list[RoiSettings] = Field(default_factory=list)
    baseline_boxes: list[tuple[float, float, float, float]] = Field(default_factory=list)


class Settings(BaseModel):
    profile: str = "default"
    app: AppSettings = Field(default_factory=AppSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    person_filter: PersonFilterSettings = Field(default_factory=PersonFilterSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    notifiers: NotifierSettings = Field(default_factory=NotifierSettings)
    cameras: list[CameraSettings] = Field(default_factory=list)

    # ---- resolved paths -------------------------------------------------
    def resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def outputs_path(self) -> Path:
        return self.resolve(self.storage.outputs_dir)

    @property
    def weights_path(self) -> Path:
        return self.resolve(self.model.weights)

    def camera(self, camera_id: str) -> CameraSettings | None:
        return next((c for c in self.cameras if c.id == camera_id), None)


# --------------------------------------------------------------------------- loading
_DIRECT_ENV = {
    "OIL_HOST": ("app", "host"),
    "OIL_PORT": ("app", "port"),
    "OIL_LOG_LEVEL": ("app", "log_level"),
    "OIL_API_KEY": ("app", "api_key"),
    "OIL_MODEL_WEIGHTS": ("model", "weights"),
    "OIL_MODEL_DEVICE": ("model", "device"),
    "OIL_OUTPUTS_DIR": ("storage", "outputs_dir"),
    "OIL_BACKEND_WEBHOOK_URL": ("notifiers", "webhook", "url"),
    "OIL_BACKEND_API_KEY": ("notifiers", "webhook", "api_key"),
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _set_path(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = data
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_settings(config_path: Path | None = None, profile: str | None = None,
                  env: dict[str, str] | None = None) -> Settings:
    if env is None:
        load_dotenv(PROJECT_ROOT / ".env")
        env = dict(os.environ)

    profile = profile or env.get("OIL_PROFILE", "default")
    data = _read_yaml(config_path or CONFIG_DIR / "default.yaml")
    if profile != "default":
        profile_file = CONFIG_DIR / "profiles" / f"{profile}.yaml"
        if not profile_file.is_file():
            raise FileNotFoundError(f"Unknown profile '{profile}': {profile_file} not found")
        data = _deep_merge(data, _read_yaml(profile_file))
    data["profile"] = profile

    for name, path in _DIRECT_ENV.items():
        if env.get(name):
            _set_path(data, path, yaml.safe_load(env[name]))

    # Generic override: OIL__RUNTIME__IDLE_FPS=3  ->  runtime.idle_fps = 3
    for name, value in env.items():
        if name.startswith("OIL__"):
            path = tuple(part.lower() for part in name[5:].split("__") if part)
            if path:
                _set_path(data, path, yaml.safe_load(value))

    # OIL_CAMERA_SOURCE changes the first camera (handy for quick tests)
    if env.get("OIL_CAMERA_SOURCE") and data.get("cameras"):
        data["cameras"][0]["source"] = env["OIL_CAMERA_SOURCE"]

    # Setting the backend URL in .env is enough to turn the webhook on
    if env.get("OIL_BACKEND_WEBHOOK_URL") and "OIL__NOTIFIERS__WEBHOOK__ENABLED" not in env:
        _set_path(data, ("notifiers", "webhook", "enabled"), True)

    return Settings.model_validate(data)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
