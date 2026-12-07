from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.api.deps import require_api_key, require_model
from app.container import ServiceContainer
from app.schemas.detection import ImageAnalysis, VideoJob
from app.services.media_analyzer import InvalidMedia

router = APIRouter(prefix="/api/v1", tags=["detection"], dependencies=[Depends(require_api_key)])

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}
CHUNK = 1024 * 1024


def _suffix(upload: UploadFile, allowed: set[str]) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"Unsupported file type '{suffix}'. Allowed: {sorted(allowed)}")
    return suffix


@router.post("/detect/image", response_model=ImageAnalysis,
             summary="Segment oil / pipe leaks / water in one image (no temporal logic)")
async def detect_image(file: UploadFile = File(...),
                       save_annotated: bool = Form(True),
                       container: ServiceContainer = Depends(require_model)) -> ImageAnalysis:
    _suffix(file, IMAGE_TYPES)
    data = await file.read()
    if len(data) > container.settings.storage.max_upload_mb * CHUNK:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File too large")
    try:
        return await run_in_threadpool(container.images.analyze, data, save_annotated)
    except InvalidMedia as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc


@router.post("/detect/video", response_model=VideoJob, status_code=status.HTTP_202_ACCEPTED,
             summary="Analyse a video file in the background with the full temporal logic")
async def detect_video(file: UploadFile = File(...),
                       publish_events: bool = Form(False, description="Also store / push / forward its alerts"),
                       container: ServiceContainer = Depends(require_model)) -> VideoJob:
    suffix = _suffix(file, VIDEO_TYPES)
    job_id, path = container.videos.new_upload_path(suffix)
    limit, size = container.settings.storage.max_upload_mb * CHUNK, 0
    with open(path, "wb") as out:
        while chunk := await file.read(CHUNK):
            size += len(chunk)
            if size > limit:
                out.close()
                path.unlink(missing_ok=True)
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File too large")
            out.write(chunk)
    return container.videos.submit(job_id, path, file.filename or path.name, publish=publish_events)


@router.get("/jobs", response_model=list[VideoJob], summary="All video jobs, newest first")
def list_jobs(container: ServiceContainer = Depends(require_model)) -> list[VideoJob]:
    return container.videos.list()


@router.get("/jobs/{job_id}", response_model=VideoJob, summary="Status and result of one video job")
def get_job(job_id: str, container: ServiceContainer = Depends(require_model)) -> VideoJob:
    job = container.videos.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job
