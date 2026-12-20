"""
Health controller.

Controllers sit between routes and services: they pull whatever they
need from the request/app context, call the service, and shape the
result into the standard response envelope. Routes stay a one-line
dispatch; services stay framework-agnostic.
"""

from flask import current_app

from app.errors.exceptions import ServiceUnavailableAPIError
from app.services.health_service import HealthService
from app.utils.responses import success_response


def get_health():
    service = HealthService(
        version=current_app.config["API_VERSION"],
        environment=current_app.config["ENV"],
    )
    status = service.get_status()
    if not status["database"]["reachable"]:
        raise ServiceUnavailableAPIError(
            "Database service is unavailable",
            details=status,
        )
    return success_response(data=status, message="Service is healthy")
