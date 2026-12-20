"""
Extension registration: CORS, HTTP security headers, and rate limiting.
"""

from flask import g, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address


def _rate_limit_key() -> str:
    uid = getattr(g, "current_user_id", None)
    if isinstance(uid, str) and uid:
        return f"user:{uid}"
    return get_remote_address()


limiter = Limiter(
    key_func=_rate_limit_key,
    default_limits=[],
    headers_enabled=True,
)


def init_limiter(app) -> None:
    """Initialize Flask-Limiter from application configuration."""
    limiter.enabled = bool(app.config.get("RATELIMIT_ENABLED", True))
    limiter.init_app(app)
    storage_uri = str(app.config.get("RATELIMIT_STORAGE_URI", "memory://")).strip()
    if (
        limiter.enabled
        and app.config.get("ENV") == "production"
        and storage_uri.startswith("memory://")
    ):
        app.logger.warning(
            "Flask-Limiter is using in-memory storage ('memory://') in production. "
            "Configure RATELIMIT_STORAGE_URI (e.g., redis://...) with the 'redis' package "
            "before scaling to multiple worker processes or hosts."
        )


def init_security_headers(app) -> None:
    """Attach defensive HTTP security headers on every response."""

    @app.after_request
    def _apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Content-Security-Policy", "default-src 'self'")
        if app.config.get("ENV") == "production":
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response


def init_cors(app) -> None:
    def _cors_settings():
        origins = app.config.get("CORS_ORIGINS", [])
        supports_credentials = app.config.get("CORS_SUPPORTS_CREDENTIALS", False)
        return origins, supports_credentials

    def _origin_allowed(origin: str, origins: list[str], supports_credentials: bool) -> bool:
        return ("*" in origins and not supports_credentials) or (origin in origins)

    @app.after_request
    def _apply_cors_headers(response):
        origins, supports_credentials = _cors_settings()
        origin = request.headers.get("Origin")
        if origin and _origin_allowed(origin, origins, supports_credentials):
            response.headers["Access-Control-Allow-Origin"] = (
                "*" if ("*" in origins and not supports_credentials) else origin
            )
            response.headers["Vary"] = "Origin"
            if supports_credentials and "*" not in origins:
                response.headers["Access-Control-Allow-Credentials"] = "true"
        return response

    @app.before_request
    def _handle_preflight():
        if request.method == "OPTIONS":
            origins, supports_credentials = _cors_settings()
            origin = request.headers.get("Origin")
            response = app.make_default_options_response()
            if origin and _origin_allowed(origin, origins, supports_credentials):
                response.headers["Access-Control-Allow-Origin"] = (
                    "*" if ("*" in origins and not supports_credentials) else origin
                )
                response.headers["Vary"] = "Origin"
                if supports_credentials and "*" not in origins:
                    response.headers["Access-Control-Allow-Credentials"] = "true"
                response.headers["Access-Control-Allow-Methods"] = (
                    "GET, POST, PUT, PATCH, DELETE, OPTIONS"
                )
                response.headers["Access-Control-Allow-Headers"] = (
                    request.headers.get(
                        "Access-Control-Request-Headers", "Content-Type, Authorization"
                    )
                )
                response.headers["Access-Control-Max-Age"] = "600"
            return response
