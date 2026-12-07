from app.api.routes import cameras, detection, events, health, ws

ALL_ROUTERS = [health.router, detection.router, cameras.router, events.router, ws.router]

__all__ = ["ALL_ROUTERS"]
