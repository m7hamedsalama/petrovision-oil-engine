"""End-to-end service tests without FastAPI: video jobs and a live pipeline fed by a video file."""

import time

import cv2
import numpy as np

from app.container import ServiceContainer
from app.schemas.camera import CameraState
from app.schemas.detection import JobStatus


def _write_video(path, seconds=20, fps=10, size=(320, 240)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(seconds * fps):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path


def _wait(predicate, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_image_analysis(settings, fake_engine):
    c = ServiceContainer.build(settings, engine=fake_engine)
    ok, buf = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    result = c.images.analyze(buf.tobytes())
    assert result.leak_found and result.detections[0].class_name == "oil_leak"
    assert (settings.outputs_path / "processed" / "images" / f"{result.image_id}.jpg").is_file()


def test_video_job_produces_events_and_video(settings, fake_engine, tmp_path):
    c = ServiceContainer.build(settings, engine=fake_engine)
    job_id, upload = c.videos.new_upload_path(".mp4")
    upload.write_bytes(_write_video(tmp_path / "clip.mp4").read_bytes())
    c.videos.submit(job_id, upload, "clip.mp4")
    assert _wait(lambda: c.videos.get(job_id).status in (JobStatus.done, JobStatus.failed))
    job = c.videos.get(job_id)
    assert job.status == JobStatus.done, job.error
    assert [e.level.value for e in job.result.events] == ["suspected", "leak"]
    assert job.result.leak_confirmed and job.result.frames_analysed > 50
    assert (settings.outputs_path / "processed" / "videos" / f"{job_id}.mp4").is_file()
    assert c.store.list()[0] == 0                       # publish_events=False keeps the history clean
    assert not upload.exists()                          # upload removed after processing


def test_live_pipeline_on_a_video_file(settings, fake_engine, tmp_path):
    settings.cameras[0].source = str(_write_video(tmp_path / "live.mp4", seconds=14))
    settings.runtime.idle_fps = settings.runtime.boost_fps = 10
    c = ServiceContainer.build(settings, engine=fake_engine)
    status = c.streams.start("cam-01")
    assert status.state in (CameraState.starting, CameraState.running)
    assert _wait(lambda: c.streams.status("cam-01").state == CameraState.ended, timeout=30)
    total, events = c.store.list(camera_id="cam-01")
    assert [e.level.value for e in reversed(events)] == ["suspected", "leak"]
    assert c.store.snapshot_path(events[0].event_id) is not None
    assert c.streams.pipeline("cam-01").latest_jpeg() is not None
    c.shutdown()
