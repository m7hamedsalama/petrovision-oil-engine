"""
WebSocket: ws://<host>:8001/ws/alerts[?camera_id=cam-01][&api_key=...]

Each message is one AlertEvent as JSON. The server also sends {"type": "ping"} every
30 s so proxies keep the connection open.
"""

from __future__ import annotations

import asyncio
import secrets

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status

router = APIRouter(tags=["live alerts"])

PING_SECONDS = 30.0


@router.websocket("/ws/alerts")
async def alerts_ws(websocket: WebSocket, camera_id: str | None = Query(None),
                    api_key: str | None = Query(None)) -> None:
    container = websocket.app.state.container
    expected = container.settings.app.api_key
    supplied = api_key or websocket.headers.get("x-api-key")
    if expected and not (supplied and secrets.compare_digest(supplied, expected)):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    queue = container.bus.subscribe()
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=PING_SECONDS)
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})
                continue
            if camera_id and event.camera_id != camera_id:
                continue
            await websocket.send_text(event.model_dump_json())
    except WebSocketDisconnect:
        pass
    finally:
        container.bus.unsubscribe(queue)
