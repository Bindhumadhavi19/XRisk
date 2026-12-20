"""
Health service.

Business logic for the health check lives here, not in the route or
controller. It takes plain arguments and returns plain data structures,
so it can be unit tested without spinning up Flask or an HTTP client.
"""

import time
from typing import Callable

from app.database.mongo import ping_db

_SERVICE_START_TIME = time.monotonic()


class HealthService:
    def __init__(
        self,
        version: str,
        environment: str,
        db_ping: Callable[[], bool] = ping_db,
    ):
        self.version = version
        self.environment = environment
        self.db_ping = db_ping

    def get_status(self) -> dict:
        """Return the current health status. No secrets or config values included."""
        try:
            db_reachable = bool(self.db_ping())
        except Exception:
            db_reachable = False

        uptime_seconds = round(time.monotonic() - _SERVICE_START_TIME, 2)
        return {
            "status": "ok" if db_reachable else "degraded",
            "version": self.version,
            "environment": self.environment,
            "uptime_seconds": uptime_seconds,
            "database": {
                "status": "up" if db_reachable else "down",
                "reachable": db_reachable,
            },
        }
