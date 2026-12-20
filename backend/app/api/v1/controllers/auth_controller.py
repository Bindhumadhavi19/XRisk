"""
Authentication controller for user registration, login, session check, and logout.
"""

from flask import g, request

from app.errors.exceptions import ValidationAPIError
from app.services.auth_service import AuthService
from app.utils.responses import success_response


def _require_json_dict() -> dict:
    if not request.is_json:
        raise ValidationAPIError(
            "Request body must be valid JSON.",
            details={"body": "Send application/json payload."},
        )
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValidationAPIError(
            "Request body must be a JSON object.",
            details={"body": "Expected a JSON object."},
        )
    return payload


def register():
    payload = _require_json_dict()
    auth_res = AuthService().register_user(
        name=payload.get("name"),
        email=payload.get("email"),
        password=payload.get("password"),
    )
    return success_response(
        data=auth_res,
        message="Account registered successfully",
        status_code=201,
    )


def login():
    payload = _require_json_dict()
    auth_res = AuthService().login_user(
        email=payload.get("email"),
        password=payload.get("password"),
    )
    return success_response(
        data=auth_res,
        message="Authenticated successfully",
        status_code=200,
    )


def me():
    return success_response(
        data={"user": g.current_user},
        message="Authenticated session retrieved successfully",
        status_code=200,
    )


def logout():
    return success_response(
        data={"logged_out": True},
        message="Signed out successfully",
        status_code=200,
    )
