"""
Health service.

Business logic for the health check lives here, not in the route or
controller. It takes plain arguments and returns plain data structures,
so it can be unit tested without spinning up Flask or an HTTP client.
"""

import time

_SERVICE_START_TIME = time.monotonic()


class HealthService:
    def __init__(self, version: str, environment: str):
        self.version = version
        self.environment = environment

    def get_status(self) -> dict:
        """Return the current health status. No secrets or config values included."""
        uptime_seconds = round(time.monotonic() - _SERVICE_START_TIME, 2)
        return {
            "status": "ok",
            "version": self.version,
            "environment": self.environment,
            "uptime_seconds": uptime_seconds,
        }
