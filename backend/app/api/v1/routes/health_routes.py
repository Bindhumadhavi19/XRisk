"""
Health routes.

Route functions must stay thin: parse nothing, decide nothing, just
dispatch to a controller. All logic lives in app/api/v1/controllers
and app/services.
"""

from flask import Blueprint

from app.api.v1.controllers import health_controller

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health():
    return health_controller.get_health()
