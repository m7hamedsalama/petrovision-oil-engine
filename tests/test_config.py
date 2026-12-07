from app.core.config import load_settings


def test_default_config_is_valid():
    s = load_settings(env={})
    assert s.profile == "default"
    assert s.model.classes == ["oil_leak", "pipe_leak", "water"]
    assert set(s.tracker.leak_classes) == {"oil_leak", "pipe_leak"}
    assert "water" not in s.tracker.leak_classes
    assert s.cameras and s.cameras[0].id == "cam-01"
    assert s.alerts.levels["leak"].severity == "critical"


def test_profiles_override_defaults():
    laptop = load_settings(env={"OIL_PROFILE": "laptop"})
    assert laptop.cameras[0].autostart is True
    assert laptop.runtime.idle_fps == 3
    edge = load_settings(env={"OIL_PROFILE": "edge"})
    assert edge.model.weights.endswith(".engine")
    assert edge.tracker.persist_hits == 8          # untouched values come from default.yaml


def test_env_overrides():
    s = load_settings(env={
        "OIL_API_KEY": "secret",
        "OIL_CAMERA_SOURCE": "rtsp://u:p@10.0.0.5:554/stream1",
        "OIL_BACKEND_WEBHOOK_URL": "http://backend:8000/api/alerts",
        "OIL__RUNTIME__IDLE_FPS": "2",
        "OIL__TRACKER__CONFIRM_SECONDS": "15",
    })
    assert s.app.api_key == "secret"
    assert s.cameras[0].source.startswith("rtsp://")
    assert s.notifiers.webhook.enabled and s.notifiers.webhook.url.endswith("/api/alerts")
    assert s.runtime.idle_fps == 2
    assert s.tracker.confirm_seconds == 15


def test_unknown_profile_fails_fast():
    import pytest

    with pytest.raises(FileNotFoundError):
        load_settings(env={"OIL_PROFILE": "does-not-exist"})
