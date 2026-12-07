from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_container, require_api_key
from app.container import ServiceContainer
from app.schemas.system import Health, ModelInfo

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health, summary="Liveness check (no API key needed)")
def health(container: ServiceContainer = Depends(get_container)) -> Health:
    s = container.settings
    return Health(status="ok", service=s.app.name, version=s.app.version, profile=s.profile,
                  model_loaded=container.engine.is_loaded, cameras_running=container.streams.running_count)


@router.get("/api/v1/model", response_model=ModelInfo, dependencies=[Depends(require_api_key)],
            summary="Loaded model and its classes")
def model_info(container: ServiceContainer = Depends(get_container)) -> ModelInfo:
    return ModelInfo(**container.engine.info(), leak_classes=container.settings.tracker.leak_classes)
