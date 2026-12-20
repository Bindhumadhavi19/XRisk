"""
Centralized error handling.

Every error -- whether raised deliberately by application code
(APIError subclasses), raised by Flask/Werkzeug for routing issues
(404, 405, ...), or an unexpected exception -- is funneled through
here and turned into the same JSON envelope. No stack trace, internal
message, or config/secret value is ever included in the response body;
full details go to the structured logger only.
"""

from flask import current_app
from flask_limiter.errors import RateLimitExceeded
from werkzeug.exceptions import HTTPException

from app.errors.exceptions import APIError
from app.utils.responses import error_response


def register_error_handlers(app) -> None:
    @app.errorhandler(APIError)
    def handle_api_error(err: APIError):
        current_app.logger.warning(
            "handled API error: %s", err.message, extra={"status_code": err.status_code}
        )
        return error_response(err.code, err.message, err.status_code, err.details)

    @app.errorhandler(RateLimitExceeded)
    def handle_rate_limit(err: RateLimitExceeded):
        current_app.logger.warning(
            "rate limit exceeded: %s", getattr(err, "description", ""), extra={"status_code": 429}
        )
        return error_response(
            "RATE_LIMIT_EXCEEDED",
            "Too many requests. Please slow down and try again shortly.",
            429,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException):
        # Covers 404 (unknown route), 405 (wrong method), 415 (bad content type), etc.
        current_app.logger.info(
            "http exception: %s", err.description, extra={"status_code": err.code}
        )
        code = (err.name or "HTTP_ERROR").upper().replace(" ", "_")
        return error_response(code, err.description or err.name, err.code or 500)

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception):
        # Never leak the raw exception message or a traceback to the client.
        current_app.logger.exception("unhandled exception")
        return error_response(
            "INTERNAL_SERVER_ERROR",
            "An unexpected error occurred. Please try again later.",
            500,
        )
