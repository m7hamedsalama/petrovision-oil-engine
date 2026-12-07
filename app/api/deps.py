"""Shared FastAPI dependencies."""

from __future__ import annotations

import secrets

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.container import ServiceContainer

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


def require_api_key(api_key: str | None = Security(_api_key_header),
                    container: ServiceContainer = Depends(get_container)) -> None:
    """No-op when app.api_key is empty (local development)."""
    expected = container.settings.app.api_key
    if expected and not (api_key and secrets.compare_digest(api_key, expected)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key")


def require_model(container: ServiceContainer = Depends(get_container)) -> ServiceContainer:
    if not container.engine.is_loaded:
        try:
            container.engine.load()
        except FileNotFoundError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return container
