from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from app.api.deps import get_container, require_api_key
from app.container import ServiceContainer
from app.schemas.event import AlertEvent, EventList, Severity

router = APIRouter(prefix="/api/v1/events", tags=["events"], dependencies=[Depends(require_api_key)])


@router.get("", response_model=EventList, summary="Alert history, newest first")
def list_events(camera_id: str | None = None,
                severity: Severity | None = None,
                limit: int = Query(50, ge=1, le=500),
                offset: int = Query(0, ge=0),
                container: ServiceContainer = Depends(get_container)) -> EventList:
    total, items = container.store.list(camera_id=camera_id, severity=severity, limit=limit, offset=offset)
    return EventList(total=total, items=items)


@router.get("/{event_id}", response_model=AlertEvent, summary="One alert")
def get_event(event_id: str, container: ServiceContainer = Depends(get_container)) -> AlertEvent:
    event = container.store.get(event_id)
    if event is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Event not found")
    return event


@router.get("/{event_id}/snapshot", summary="Annotated frame saved with the alert",
            responses={200: {"content": {"image/jpeg": {}}}})
def get_snapshot(event_id: str, container: ServiceContainer = Depends(get_container)) -> FileResponse:
    path = container.store.snapshot_path(event_id)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Snapshot not found")
    return FileResponse(path, media_type="image/jpeg")
