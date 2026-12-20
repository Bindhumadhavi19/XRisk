"""
API v1 package.

`create_v1_blueprint()` builds a single versioned blueprint
(mounted at API_PREFIX, e.g. /api/v1) and registers every v1
sub-blueprint onto it. Adding a new resource means adding a new
routes module here -- it never touches app/__init__.py, and adding a
v2 later means creating app/api/v2 without changing v1 at all.
"""

from flask import Blueprint

from app.api.v1.routes.auth_routes import auth_bp
from app.api.v1.routes.health_routes import health_bp
from app.api.v1.routes.prediction_routes import prediction_bp


def create_v1_blueprint() -> Blueprint:
    v1_bp = Blueprint("api_v1", __name__)
    v1_bp.register_blueprint(health_bp)
    v1_bp.register_blueprint(auth_bp)
    v1_bp.register_blueprint(prediction_bp)
    return v1_bp
