"""
Authentication decorators.

No auth is required yet (only a public health-check endpoint exists),
but the pattern is established here so future protected endpoints have
a single, centralized place to enforce it rather than ad-hoc checks in
route functions.
"""

from functools import wraps

from flask import request

from app.errors.exceptions import UnauthorizedAPIError


def require_api_token(view_func):
    """Example bearer-token guard for future protected endpoints.

    Not applied to any route in this foundation; kept here as the
    established pattern for when authenticated endpoints are added.
    """

    @wraps(view_func)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or len(auth_header) <= len("Bearer "):
            raise UnauthorizedAPIError("A valid bearer token is required.")
        # Token verification logic (JWT decode, DB lookup, etc.) goes here.
        return view_func(*args, **kwargs)

    return wrapper
