"""
Authentication routes: registration, login, session verification, and logout.
"""

from flask import Blueprint, current_app

from app.api.v1.controllers import auth_controller
from app.auth.decorators import require_auth
from app.extensions import limiter

auth_bp = Blueprint("auth", __name__)


@auth_bp.post("/auth/register")
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_AUTH", "20 per minute"),
    scope="auth",
)
def register_route():
    return auth_controller.register()


@auth_bp.post("/auth/login")
@limiter.shared_limit(
    lambda: current_app.config.get("RATELIMIT_AUTH", "20 per minute"),
    scope="auth",
)
def login_route():
    return auth_controller.login()


@auth_bp.get("/auth/me")
@require_auth
def me_route():
    return auth_controller.me()


@auth_bp.post("/auth/logout")
@require_auth
def logout_route():
    return auth_controller.logout()
