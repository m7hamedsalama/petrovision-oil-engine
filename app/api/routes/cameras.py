from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_container, require_api_key, require_model
from app.container import ServiceContainer
from app.schemas.camera import CameraList, CameraStartRequest, CameraStatus
from app.services.stream_manager import CameraNotFound

router = APIRouter(prefix="/api/v1/cameras", tags=["cameras"], dependencies=[Depends(require_api_key)])

BOUNDARY = "frame"


def _not_found(camera_id: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"Camera '{camera_id}' is not in the config")


@router.get("", response_model=CameraList, summary="All configured cameras and their state")
def list_cameras(container: ServiceContainer = Depends(get_container)) -> CameraList:
    return CameraList(items=container.streams.list())


@router.get("/{camera_id}", response_model=CameraStatus, summary="Live status of one camera")
def camera_status(camera_id: str, container: ServiceContainer = Depends(get_container)) -> CameraStatus:
    try:
        return container.streams.status(camera_id)
    except CameraNotFound:
        raise _not_found(camera_id) from None


@router.post("/{camera_id}/start", response_model=CameraStatus, summary="Start live detection")
def start_camera(camera_id: str, body: CameraStartRequest | None = Body(default=None),
                 container: ServiceContainer = Depends(require_model)) -> CameraStatus:
    try:
        return container.streams.start(camera_id, source=body.source if body else None)
    except CameraNotFound:
        raise _not_found(camera_id) from None


@router.post("/{camera_id}/stop", response_model=CameraStatus, summary="Stop live detection")
def stop_camera(camera_id: str, container: ServiceContainer = Depends(get_container)) -> CameraStatus:
    try:
        return container.streams.stop(camera_id)
    except CameraNotFound:
        raise _not_found(camera_id) from None


@router.get("/{camera_id}/frame", summary="Latest annotated frame (JPEG)",
            responses={200: {"content": {"image/jpeg": {}}}})
def latest_frame(camera_id: str, container: ServiceContainer = Depends(get_container)) -> Response:
    try:
        pipeline = container.streams.pipeline(camera_id)
    except CameraNotFound:
        raise _not_found(camera_id) from None
    jpeg = pipeline.latest_jpeg() if pipeline else None
    if jpeg is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No frame yet: start the camera first")
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/{camera_id}/stream", summary="Live annotated MJPEG stream (use it as <img src=...>)")
async def mjpeg_stream(camera_id: str, container: ServiceContainer = Depends(get_container)) -> StreamingResponse:
    try:
        pipeline = container.streams.pipeline(camera_id)
    except CameraNotFound:
        raise _not_found(camera_id) from None
    if pipeline is None or not pipeline.is_running:
        raise HTTPException(status.HTTP_409_CONFLICT, "Camera is not running: POST .../start first")
    period = 1.0 / max(container.settings.runtime.preview_fps, 1.0)

    async def frames() -> AsyncIterator[bytes]:
        last = None
        while pipeline.is_running:
            jpeg = pipeline.latest_jpeg()
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                       ).encode() + jpeg + b"\r\n"
            await asyncio.sleep(period)

    return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}")
