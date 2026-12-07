"""
PetroVision 360 - Oil Leak Engine (FastAPI).

Run:
    uvicorn app.main:app --host 0.0.0.0 --port 8001
    python -m app.main                     # same, using host/port from the config
Docs:
    http://localhost:8001/docs             # Swagger UI
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import ALL_ROUTERS
from app.container import ServiceContainer
from app.core.config import Settings, get_settings
from app.core.logging import get_logger, setup_logging

log = get_logger(__name__)

DESCRIPTION = """
Real-time **oil leak**, **pipe leak / drip** and **water** segmentation on RGB cameras,
with temporal confirmation (persistence + growth) before an alarm is raised.

* `warning`  (amber `#FFC107`) - suspected leak, keep watching
* `critical` (red `#D32F2F`) - leak confirmed, raise the alarm

Alerts reach the backend by **webhook**, **WebSocket** (`/ws/alerts`) or **MQTT** with the
same `AlertEvent` JSON. See `docs/API.md`.
"""


def create_app(settings: Settings | None = None, container: ServiceContainer | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.app.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container.bus.bind_loop(asyncio.get_running_loop())
        await asyncio.to_thread(app.state.container.startup)
        log.info("%s v%s ready (profile=%s)", settings.app.name, settings.app.version, settings.profile)
        yield
        app.state.container.shutdown()

    app = FastAPI(title=settings.app.name, version=settings.app.version, description=DESCRIPTION,
                  lifespan=lifespan)
    app.state.container = container or ServiceContainer.build(settings)
    app.add_middleware(CORSMiddleware, allow_origins=settings.app.cors_origins,
                       allow_methods=["*"], allow_headers=["*"])
    for router in ALL_ROUTERS:
        app.include_router(router)
    # snapshots, annotated images and processed videos: /media/...
    app.mount("/media", StaticFiles(directory=settings.outputs_path), name="media")
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("app.main:app", host=s.app.host, port=s.app.port, reload=False)
