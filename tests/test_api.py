"""API tests with a fake model (needs fastapi + httpx: pip install -r requirements-dev.txt)."""

import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.container import ServiceContainer  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture
def client(settings, fake_engine):
    container = ServiceContainer.build(settings, engine=fake_engine)
    with TestClient(create_app(settings, container)) as c:
        yield c


def _jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    return buf.tobytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/api/v1/model")
    assert r.status_code == 200
    assert r.json()["leak_classes"] == ["oil_leak", "pipe_leak"]


def test_detect_image(client):
    r = client.post("/api/v1/detect/image", files={"file": ("frame.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["leak_found"] is True and body["detections"][0]["class_name"] == "oil_leak"
    assert client.get(body["annotated_image_url"]).status_code == 200


def test_rejects_wrong_file_type(client):
    r = client.post("/api/v1/detect/image", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_video_job_confirms_leak(client, tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(10 * 20):                         # 20 s of video, fake model sees oil every frame
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    r = client.post("/api/v1/detect/video", files={"file": ("clip.mp4", path.read_bytes(), "video/mp4")})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    for _ in range(100):
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert job["result"]["leak_confirmed"] is True     # area constant but conf 0.9 >= confirm_conf
    assert [e["level"] for e in job["result"]["events"]] == ["suspected", "leak"]


def test_cameras_and_events(client):
    assert client.get("/api/v1/cameras").json()["items"][0]["camera_id"] == "cam-01"
    assert client.get("/api/v1/cameras/nope").status_code == 404
    assert client.get("/api/v1/events").json()["total"] == 0


def test_api_key_is_enforced(settings, fake_engine):
    settings.app.api_key = "k"
    container = ServiceContainer.build(settings, engine=fake_engine)
    with TestClient(create_app(settings, container)) as c:
        assert c.get("/api/v1/model").status_code == 401
        assert c.get("/api/v1/model", headers={"X-API-Key": "k"}).status_code == 200
        assert c.get("/health").status_code == 200   # health stays open
