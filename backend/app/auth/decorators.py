"""
Authentication and authorization decorators.

Enforces signed JWT Bearer token authentication on protected API endpoints
and attaches authenticated user context to `flask.g`.
"""

from functools import wraps

from flask import g, request

from app.errors.exceptions import UnauthorizedAPIError
from app.services.auth_service import AuthService


def get_current_user_id() -> str:
    """Return the authenticated user_id for the active request, or raise 401."""
    user_id = getattr(g, "current_user_id", None)
    if not isinstance(user_id, str) or not user_id.strip():
        raise UnauthorizedAPIError("Authentication is required.")
    return user_id


def require_auth(view_func):
    """Require a valid Bearer JWT access token in the Authorization header."""

    @wraps(view_func)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or len(auth_header) <= len("Bearer "):
            raise UnauthorizedAPIError(
                "Authentication required. Provide a valid 'Bearer <token>' header."
            )

        token = auth_header[len("Bearer ") :].strip()
        if not token:
            raise UnauthorizedAPIError("Authentication token is missing.")

        user = AuthService().verify_access_token(token)
        g.current_user = user
        g.current_user_id = user["user_id"]
        return view_func(*args, **kwargs)

    return wrapper


# Backwards-compatible alias for any callers importing `require_api_token`
require_api_token = require_auth
