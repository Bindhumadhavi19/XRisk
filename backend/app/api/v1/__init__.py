"""
API v1 package.

`create_v1_blueprint()` builds a single versioned blueprint
(mounted at API_PREFIX, e.g. /api/v1) and registers every v1
sub-blueprint onto it. Adding a new resource means adding a new
routes module here -- it never touches app/__init__.py, and adding a
v2 later means creating app/api/v2 without changing v1 at all.
"""

from flask import Blueprint

from app.api.v1.routes.health_routes import health_bp


def create_v1_blueprint() -> Blueprint:
    v1_bp = Blueprint("api_v1", __name__)
    v1_bp.register_blueprint(health_bp)
    return v1_bp
